#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Run the ATV-Pruning LLaVA-NeXT port with independent calibration datasets.

Usage:
  bash run_atv_calibrations.sh [SPARSITY_RATIO] [SPARSITY_TYPE] [DATASET ...]

Defaults:
  SPARSITY_RATIO=0.5
  SPARSITY_TYPE=unstructured
  DATASETs=mmbench mmmu okvqa mathvista

Examples:
  ATV_DRY_RUN=1 bash run_atv_calibrations.sh
  ATV_CUDA_DEVICE=0 bash run_atv_calibrations.sh 0.5 unstructured okvqa

Useful environment overrides:
  ATV_LLAVA_PROJECT_DIR  TAMP checkout containing the LLaVA ATV port
  ATV_MODEL_DIR          parent directory containing the base model
  ATV_MODEL_NAME         base-model directory name
  ATV_CALIB_DIR          converted calibration directory
  ATV_IMAGE_ROOT         value passed as --image_folder
  ATV_RESULTS_DIR        parent directory for pruned models
  ATV_LOG_DIR            directory for run logs
  ATV_CUDA_DEVICE        CUDA device index (default: 0)
  ATV_LLAVA_PYTHON       TAMP/LLaVA Python executable
  ATV_NSAMPLES           calibration sample count (default: 128)
  ATV_SEED               random seed (default: 42)
  ATV_ALPHA              visual-token selection alpha (default: 1)
  ATV_DRY_RUN            set to 1 to validate and print commands only
  ATV_OVERWRITE          set to 1 to allow an existing output directory
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

sparsity_ratio="${1:-0.5}"
sparsity_type="${2:-unstructured}"
if (( $# >= 2 )); then
  shift 2
else
  shift $#
fi

if (( $# > 0 )); then
  datasets=("$@")
else
  datasets=(mmbench mmmu okvqa mathvista)
fi

project_dir="${ATV_LLAVA_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
model_dir="${ATV_MODEL_DIR:-/private/workspace/hycui/model}"
model_name="${ATV_MODEL_NAME:-llama3-llava-next-8b}"
calib_dir="${ATV_CALIB_DIR:-/private/workspace/hycui/mfs/calibration_sharegpt4v}"
image_root="${ATV_IMAGE_ROOT:-/private/workspace/hycui/mfs}"
results_dir="${ATV_RESULTS_DIR:-${model_dir}/atv_pruned}"
log_dir="${ATV_LOG_DIR:-/private/workspace/hycui/mfs/atv_logs}"
cuda_device="${ATV_CUDA_DEVICE:-0}"
python_bin="${ATV_LLAVA_PYTHON:-/private/workspace/hycui/envs/tamp/bin/python}"
nsamples="${ATV_NSAMPLES:-128}"
seed="${ATV_SEED:-42}"
alpha="${ATV_ALPHA:-1}"
dry_run="${ATV_DRY_RUN:-0}"
overwrite="${ATV_OVERWRITE:-0}"

case "${sparsity_type}" in
  unstructured|4:8|2:4) ;;
  *)
    echo "error: unsupported sparsity type: ${sparsity_type}" >&2
    exit 2
    ;;
esac

if ! awk -v ratio="${sparsity_ratio}" \
  'BEGIN { exit !(ratio > 0 && ratio < 1) }'; then
  echo "error: sparsity ratio must be between 0 and 1: ${sparsity_ratio}" >&2
  exit 2
fi
if ! awk -v value="${alpha}" \
  'BEGIN { exit !(value >= 0 && value != "inf" && value != "-inf") }'; then
  echo "error: ATV_ALPHA must be finite and non-negative: ${alpha}" >&2
  exit 2
fi
if [[ "${sparsity_type}" != "unstructured" && "${sparsity_ratio}" != "0.5" ]]; then
  echo "error: 4:8 and 2:4 sparsity require SPARSITY_RATIO=0.5" >&2
  exit 2
fi
if ! [[ "${nsamples}" =~ ^[1-9][0-9]*$ ]]; then
  echo "error: ATV_NSAMPLES must be a positive integer: ${nsamples}" >&2
  exit 2
fi

evaluate_py="${project_dir}/llava/evaluate.py"
pruner_py="${project_dir}/llava/pruners/wanda_pruner.py"
model_path="${model_dir}/${model_name}"

[[ -f "${evaluate_py}" ]] || {
  echo "error: LLaVA pruning entry point not found: ${evaluate_py}" >&2
  exit 2
}
[[ -f "${pruner_py}" ]] || {
  echo "error: LLaVA ATV pruner file not found: ${pruner_py}" >&2
  exit 2
}
grep -q "class LLaVALayerATVPruner" "${pruner_py}" || {
  echo "error: LLaVA ATV migration is missing from ${pruner_py}" >&2
  exit 2
}
[[ -d "${model_path}" ]] || {
  echo "error: model directory not found: ${model_path}" >&2
  exit 2
}
[[ -d "${image_root}" ]] || {
  echo "error: image root not found: ${image_root}" >&2
  exit 2
}
command -v "${python_bin}" >/dev/null 2>&1 || {
  echo "error: Python executable not found: ${python_bin}" >&2
  exit 2
}

safe_sparsity_type="${sparsity_type//:/x}"
safe_alpha="${alpha//./p}"

export CUDA_VISIBLE_DEVICES="${cuda_device}"
export PYTHONPATH="${project_dir}${PYTHONPATH:+:${PYTHONPATH}}"

validate_calibration() {
  local data_path="$1"
  local split_path="$2"
  local task_name="$3"

  "${python_bin}" - \
    "${data_path}" \
    "${split_path}" \
    "${task_name}" \
    "${image_root}" \
    "${nsamples}" <<'PY'
import json
import os
import sys

data_path, split_path, task_name, image_root, nsamples_text = sys.argv[1:]
nsamples = int(nsamples_text)

with open(data_path, "r", encoding="utf-8") as handle:
    data = json.load(handle)
with open(split_path, "r", encoding="utf-8") as handle:
    task_split = json.load(handle)

if not isinstance(data, list):
    raise SystemExit(f"{data_path}: top-level value must be a list")
if task_name not in task_split:
    raise SystemExit(f"{split_path}: task {task_name!r} is missing")

start, end = task_split[task_name]
if not (isinstance(start, int) and isinstance(end, int)):
    raise SystemExit(f"{split_path}: task range must contain integers")
if not (0 <= start < end <= len(data)):
    raise SystemExit(
        f"{split_path}: invalid end-exclusive range [{start},{end}) "
        f"for {len(data)} records"
    )
if end - start < nsamples:
    raise SystemExit(
        f"{task_name}: only {end - start} records are available, "
        f"but ATV_NSAMPLES={nsamples}"
    )

errors = []
for index in range(start, end):
    sample = data[index]
    if not isinstance(sample, dict):
        errors.append(f"record {index}: not an object")
        continue

    image = sample.get("image")
    conversations = sample.get("conversations")
    if not isinstance(image, str) or not image:
        errors.append(f"record {index}: missing image")
    else:
        image_path = image if os.path.isabs(image) else os.path.join(image_root, image)
        if not os.path.isfile(image_path):
            errors.append(f"record {index}: image not found: {image_path}")

    if not isinstance(conversations, list) or len(conversations) != 2:
        errors.append(f"record {index}: conversations must contain two turns")
        continue
    human, assistant = conversations
    if not isinstance(human, dict) or not isinstance(assistant, dict):
        errors.append(f"record {index}: conversation turns must be objects")
        continue
    if human.get("from") != "human":
        errors.append(f"record {index}: first turn must be human")
    if assistant.get("from") != "gpt":
        errors.append(f"record {index}: second turn must be gpt")
    if not str(human.get("value", "")).startswith("<image>\n"):
        errors.append(f"record {index}: human prompt must start with <image>\\n")
    if not str(assistant.get("value", "")).strip():
        errors.append(f"record {index}: assistant answer is empty")

if errors:
    preview = "\n".join(f"  - {error}" for error in errors[:10])
    raise SystemExit(
        f"{task_name}: calibration validation failed with {len(errors)} issue(s):\n"
        f"{preview}"
    )

print(
    f"[{task_name}] ATV calibration OK: range=[{start},{end}), "
    f"available={end - start}, nsamples={nsamples}"
)
PY
}

print_command() {
  printf '  '
  printf '%q ' "$@"
  printf '\n'
}

cd "${project_dir}"

for dataset in "${datasets[@]}"; do
  data_path="${calib_dir}/${dataset}_calibration_sharegpt4v.json"
  split_path="${calib_dir}/${dataset}_task_split.json"
  run_name="${model_name}_atv_${dataset}_alpha${safe_alpha}_s${sparsity_ratio}_${safe_sparsity_type}_seed${seed}"
  save_model="${results_dir}/${run_name}"
  log_file="${log_dir}/${run_name}.log"

  [[ -f "${data_path}" ]] || {
    echo "error: calibration data not found: ${data_path}" >&2
    exit 2
  }
  [[ -f "${split_path}" ]] || {
    echo "error: task split not found: ${split_path}" >&2
    exit 2
  }

  validate_calibration "${data_path}" "${split_path}" "${dataset}"

  if [[ -e "${save_model}" && "${overwrite}" != "1" ]]; then
    echo "error: output already exists: ${save_model}" >&2
    echo "Set ATV_OVERWRITE=1 only if overwriting is intentional." >&2
    exit 2
  fi

  command=(
    "${python_bin}" "${evaluate_py}"
    --model_path "${model_path}"
    --conv_mode llava_llama_3
    --data_path "${data_path}"
    --task_split_path "${split_path}"
    --task_name "${dataset}"
    --image_folder "${image_root}"
    --seed "${seed}"
    --nsamples "${nsamples}"
    --llm_sparsity_ratio "${sparsity_ratio}"
    --vit_sparsity_ratio 0
    --sparsity_type "${sparsity_type}"
    --prune_method atv
    --token_selection atv
    --alpha "${alpha}"
    --sparsity_ratio_granularity none
    --save_model "${save_model}"
  )

  echo
  echo "===== ATV calibration: ${dataset} ====="
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  echo "Uniform LLM sparsity: ${sparsity_ratio}"
  echo "ATV alpha:            ${alpha}"
  echo "Output model:         ${save_model}"
  echo "Log file:             ${log_file}"
  print_command "${command[@]}"

  if [[ "${dry_run}" == "1" ]]; then
    echo "[${dataset}] dry-run: pruning was not started."
    continue
  fi

  mkdir -p "${results_dir}" "${log_dir}"
  "${command[@]}" 2>&1 | tee "${log_file}"
  echo "[${dataset}] completed: ${save_model}"
done
