#!/usr/bin/env bash
export CALIBRATION_PARTITION_MANIFEST="${CALIBRATION_PARTITION_MANIFEST:-/private/workspace/hycui/mfs/calibration_partitions_20261202_v2/partitions.json}"
set -Eeuo pipefail

usage() {
  local mode_label="$1"
  cat <<EOF
Run four ${mode_label} TAMP calibration prunes and evaluate every saved model
on MMBench en/dev, OK-VQA val2014, MMMU validation, and MathVista testmini full heldout.

Usage:
  bash \$0 [all|mathvista|mmbench|mmmu|okvqa] [SPARSITY]

Defaults:
  source=all, SPARSITY=0.5, 128 samples per calibration source.
  A full run produces four pruned models and runs 16 evaluations.

Shared environment overrides:
  TAMP_MATRIX_PROJECT_DIR       TAMP checkout
  TAMP_MATRIX_PYTHON            TAMP conda Python
  TAMP_MATRIX_MODEL_PATH        dense LLaVA-NeXT 8B checkpoint
  TAMP_MATRIX_CUDA_DEVICE       physical GPU index
  TAMP_MATRIX_NSAMPLES          samples per calibration source
  TAMP_MATRIX_SEED              sampling seed
  TAMP_MATRIX_RUN_PRUNE         1 by default; 0 for eval-only
  TAMP_MATRIX_RUN_EVAL          1 by default; 0 for prune-only
  TAMP_MATRIX_EVALS             "mmbench okvqa mmmu mathvista"
  TAMP_MATRIX_EVAL_LIMIT        optional lmms-eval smoke limit
  TAMP_MATRIX_DRY_RUN           1 validates and prints only
  TAMP_MATRIX_OVERWRITE         1 permits reuse of incomplete outputs
  TAMP_MATRIX_SKIP_COMPLETED    1 skips complete models/evals (default)
  TAMP_MATRIX_PRUNE_MIN_FREE_MIB
                                default 42000

Joint-mode overrides:
  TAMP_JOINT_CALIB_DIR          four image+text calibration files
  TAMP_JOINT_IMAGE_ROOT         root used to resolve calibration images
  TAMP_JOINT_RESULTS_DIR / TAMP_JOINT_LOG_DIR / TAMP_JOINT_EVAL_ROOT

Separate-mode overrides:
  TAMP_SEPARATE_DATA_PATH       combined pure-text calibration JSON
  TAMP_SEPARATE_TASK_SPLIT      four source ranges
  TAMP_SEPARATE_RESULTS_DIR / TAMP_SEPARATE_LOG_DIR /
  TAMP_SEPARATE_EVAL_ROOT
EOF
}

if [[ $# -lt 1 ]]; then
  echo "Internal error: joint/separate mode is required." >&2
  exit 2
fi
mode="$1"
shift
case "${mode}" in
  joint)
    mode_label="multimodal image+text joint"
    ;;
  separate)
    mode_label="pure-text single-modality separate"
    ;;
  *)
    echo "Internal error: unsupported TAMP mode ${mode}" >&2
    exit 2
    ;;
esac

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage "${mode_label}"
  exit 0
fi

source_arg="${1:-all}"
sparsity_ratio="${2:-${TAMP_MATRIX_SPARSITY:-0.5}}"
project_dir="${TAMP_MATRIX_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
python_bin="${TAMP_MATRIX_PYTHON:-/private/workspace/hycui/envs/tamp/bin/python}"
model_path="${TAMP_MATRIX_MODEL_PATH:-/private/workspace/hycui/model/llama3-llava-next-8b}"
cuda_device="${TAMP_MATRIX_CUDA_DEVICE:-0}"
nsamples="${TAMP_MATRIX_NSAMPLES:-128}"
seed="${TAMP_MATRIX_SEED:-42}"
run_prune="${TAMP_MATRIX_RUN_PRUNE:-1}"
run_eval="${TAMP_MATRIX_RUN_EVAL:-1}"
dry_run="${TAMP_MATRIX_DRY_RUN:-0}"
overwrite="${TAMP_MATRIX_OVERWRITE:-0}"
skip_completed="${TAMP_MATRIX_SKIP_COMPLETED:-1}"
eval_limit="${TAMP_MATRIX_EVAL_LIMIT:-}"
evals="${TAMP_MATRIX_EVALS:-mmbench okvqa mmmu mathvista}"
prune_min_free_mib="${TAMP_MATRIX_PRUNE_MIN_FREE_MIB:-42000}"

case "${source_arg}" in
  all)
    read -r -a sources <<< \
      "${TAMP_MATRIX_SOURCES:-mathvista mmbench mmmu okvqa}"
    ;;
  mathvista|mmbench|mmmu|okvqa)
    sources=("${source_arg}")
    ;;
  *)
    echo "Unsupported calibration source: ${source_arg}" >&2
    usage "${mode_label}" >&2
    exit 2
    ;;
esac

if ! awk -v value="${sparsity_ratio}" \
  'BEGIN { exit !(value > 0 && value < 1) }'; then
  echo "SPARSITY must be finite and strictly between 0 and 1." >&2
  exit 2
fi
if ! [[ "${nsamples}" =~ ^[1-9][0-9]*$ ]]; then
  echo "TAMP_MATRIX_NSAMPLES must be a positive integer." >&2
  exit 2
fi
if ! [[ "${prune_min_free_mib}" =~ ^[0-9]+$ ]]; then
  echo "TAMP_MATRIX_PRUNE_MIN_FREE_MIB must be a non-negative integer." >&2
  exit 2
fi
for flag in \
  "${run_prune}" "${run_eval}" "${dry_run}" "${overwrite}" \
  "${skip_completed}"; do
  if [[ "${flag}" != "0" && "${flag}" != "1" ]]; then
    echo "RUN/DRY_RUN/OVERWRITE/SKIP flags must be 0 or 1." >&2
    exit 2
  fi
done
if [[ "${run_prune}" == "0" && "${run_eval}" == "0" ]]; then
  echo "At least one of TAMP_MATRIX_RUN_PRUNE/RUN_EVAL must be 1." >&2
  exit 2
fi

case "${mode}" in
  joint)
    calibration_modality="multimodal"
    calib_dir="${TAMP_JOINT_CALIB_DIR:-/private/workspace/hycui/mfs/calibration_sharegpt4v}"
    image_root="${TAMP_JOINT_IMAGE_ROOT:-/private/workspace/hycui/mfs}"
    results_dir="${TAMP_JOINT_RESULTS_DIR:-/private/workspace/hycui/model/tamp_joint_pruned_answers_v1}"
    log_dir="${TAMP_JOINT_LOG_DIR:-/private/workspace/hycui/mfs/tamp_joint_logs_answers_v1}"
    eval_root="${TAMP_JOINT_EVAL_ROOT:-${project_dir}/results/tamp_joint_fourcalib_answers_v1}"
    ;;
  separate)
    calibration_modality="text"
    text_data="${TAMP_SEPARATE_DATA_PATH:-/private/workspace/hycui/mfs/calibration_answers_v1/four_calibration_qa_seed42.json}"
    text_split="${TAMP_SEPARATE_TASK_SPLIT:-/private/workspace/hycui/mfs/calibration_answers_v1/four_calibration_qa_seed42_task_split.json}"
    results_dir="${TAMP_SEPARATE_RESULTS_DIR:-/private/workspace/hycui/model/tamp_separate_pruned_answers_v1}"
    log_dir="${TAMP_SEPARATE_LOG_DIR:-/private/workspace/hycui/mfs/tamp_separate_logs_answers_v1}"
    eval_root="${TAMP_SEPARATE_EVAL_ROOT:-${project_dir}/results/tamp_separate_fourcalib_answers_v1}"
    ;;
esac

evaluate_py="${project_dir}/llava/evaluate.py"
text_preflight="${project_dir}/scripts/prune/check_tamp_text_llava_next_8b.py"
model_checker="${project_dir}/scripts/prune/check_tamp_pruned_model.py"
eval_mmbench="${project_dir}/scripts/eval/mmbench_en_dev_local.sh"
eval_okvqa="${project_dir}/scripts/eval/okvqa_val2014_local.sh"
eval_mmmu="${project_dir}/scripts/eval/mmmu_val_local.sh"
eval_mathvista="${project_dir}/scripts/eval/mathvista_testmini_full_holdout.sh"

for path in \
  "${python_bin}" "${evaluate_py}" "${model_checker}" \
  "${eval_mmbench}" "${eval_okvqa}" "${eval_mmmu}" \
  "${eval_mathvista}"; do
  [[ -e "${path}" ]] || {
    echo "Required executable or script is missing: ${path}" >&2
    exit 2
  }
done
[[ -f "${model_path}/config.json" ]] || {
  echo "Dense LLaVA model is missing: ${model_path}" >&2
  exit 2
}

for benchmark in ${evals}; do
  case "${benchmark}" in
    mmbench|okvqa|mmmu|mathvista) ;;
    *)
      echo "Unsupported benchmark in TAMP_MATRIX_EVALS: ${benchmark}" >&2
      exit 2
      ;;
  esac
done

export TAMP_PROJECT_DIR="${project_dir}"
export TAMP_PYTHON="${python_bin}"
export TAMP_EVAL_CUDA_DEVICE="${cuda_device}"
export TAMP_EVAL_LIMIT="${eval_limit}"
export TAMP_EVAL_MIN_FREE_MIB="${TAMP_MATRIX_EVAL_MIN_FREE_MIB:-24000}"
export CUDA_VISIBLE_DEVICES="${cuda_device}"
export PYTHONPATH="${project_dir}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

safe_sparsity="${sparsity_ratio//./p}"
model_name="$(basename "${model_path%/}")"

print_command() {
  printf '  '
  printf '%q ' "$@"
  printf '\n'
}

validate_joint_source() {
  local source="$1"
  local data_path="${calib_dir}/${source}_calibration_sharegpt4v.json"
  local split_path="${calib_dir}/${source}_task_split.json"
  "${python_bin}" - \
    "${data_path}" "${split_path}" "${source}" \
    "${image_root}" "${nsamples}" <<'PY'
import json
import os
import sys

data_path, split_path, source, image_root, nsamples_text = sys.argv[1:]
nsamples = int(nsamples_text)
with open(data_path, "r", encoding="utf-8") as handle:
    rows = json.load(handle)
with open(split_path, "r", encoding="utf-8") as handle:
    splits = json.load(handle)
if not isinstance(rows, list):
    raise SystemExit(f"{data_path}: top level must be a list")
bounds = splits.get(source)
if (
    not isinstance(bounds, list)
    or len(bounds) != 2
    or not all(isinstance(value, int) for value in bounds)
):
    raise SystemExit(f"{split_path}: invalid range for {source!r}")
start, end = bounds
if not 0 <= start < end <= len(rows):
    raise SystemExit(f"{source}: invalid range [{start}, {end})")
if end - start < nsamples:
    raise SystemExit(
        f"{source}: {end - start} rows are fewer than nsamples={nsamples}"
    )
errors = []
for index in range(start, end):
    row = rows[index]
    if not isinstance(row, dict):
        errors.append(f"row {index}: not an object")
        continue
    image = row.get("image")
    if not isinstance(image, str) or not image:
        errors.append(f"row {index}: missing image")
    else:
        image_path = image if os.path.isabs(image) else os.path.join(
            image_root, image
        )
        if not os.path.isfile(image_path):
            errors.append(f"row {index}: image not found: {image_path}")
    conversations = row.get("conversations")
    if not isinstance(conversations, list) or len(conversations) != 2:
        errors.append(f"row {index}: expected two conversation turns")
        continue
    human, assistant = conversations
    if (
        not isinstance(human, dict)
        or human.get("from") != "human"
        or not str(human.get("value", "")).startswith("<image>\n")
    ):
        errors.append(f"row {index}: invalid human image prompt")
    if (
        not isinstance(assistant, dict)
        or assistant.get("from") != "gpt"
        or not str(assistant.get("value", "")).strip()
    ):
        errors.append(f"row {index}: invalid assistant answer")
if errors:
    raise SystemExit(
        f"{source}: multimodal calibration failed with {len(errors)} errors:\n"
        + "\n".join(f"  - {error}" for error in errors[:10])
    )
print(
    f"Joint calibration preflight OK: source={source}, "
    f"available={end - start}, nsamples={nsamples}"
)
PY
}

preflight_eval_assets() {
  local benchmark
  for benchmark in ${evals}; do
    case "${benchmark}" in
      mmbench)
        [[ -s "${TAMP_MMBENCH_FILE:-${project_dir}/MMBench_eval/en/dev-00000-of-00001.parquet}" ]] ||
          { echo "MMBench en/dev parquet is missing." >&2; return 2; }
        ;;
      okvqa)
        [[ -s "${TAMP_OKVQA_FILE:-/private/workspace/hycui/mfs/okvqa/okvqa_val2014_local.jsonl}" ]] ||
          { echo "OK-VQA local JSONL is missing." >&2; return 2; }
        ;;
      mmmu)
        "${python_bin}" \
          "${project_dir}/lmms_tasks/mmmu_local/check_mmmu_local.py" \
          --dataset-root "${project_dir}/MMMU_single_image" \
          --model-path "${model_path}"
        ;;
      mathvista)
        [[ -s "${CALIBRATION_PARTITION_MANIFEST%/*}/evaluation/mathvista_parent.parquet" ]] ||
          { echo "MathVista testmini parquet is missing." >&2; return 2; }
        [[ -s "${CALIBRATION_PARTITION_MANIFEST}" ]] ||
          { echo "MathVista testmini annotations are missing." >&2; return 2; }
        [[ -d "${TAMP_MATHVISTA_IMAGE_DIR:-/private/workspace/hycui/mfs/mathvista/images}" ]] ||
          { echo "MathVista image directory is missing." >&2; return 2; }
        ;;
    esac
  done
  echo "All requested local evaluation assets: READY"
}

if [[ "${mode}" == "joint" ]]; then
  [[ -d "${calib_dir}" ]] || {
    echo "Joint calibration directory is missing: ${calib_dir}" >&2
    exit 2
  }
  [[ -d "${image_root}" ]] || {
    echo "Joint calibration image root is missing: ${image_root}" >&2
    exit 2
  }
  for source in "${sources[@]}"; do
    validate_joint_source "${source}"
  done
else
  [[ -f "${text_preflight}" ]] || {
    echo "Text-TAMP preflight is missing: ${text_preflight}" >&2
    exit 2
  }
  "${python_bin}" "${text_preflight}" \
    --project-dir "${project_dir}" \
    --model-path "${model_path}" \
    --data-path "${text_data}" \
    --task-split-path "${text_split}" \
    --sources "${sources[@]}" \
    --nsamples "${nsamples}"
fi
if [[ "${run_eval}" == "1" ]]; then
  preflight_eval_assets
fi

require_prune_memory() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return
  fi
  local free_mib
  free_mib="$(
    nvidia-smi --id="${cuda_device}" --query-gpu=memory.free \
      --format=csv,noheader,nounits | head -n 1 | tr -d ' '
  )"
  if [[ "${free_mib}" =~ ^[0-9]+$ ]] &&
     (( free_mib < prune_min_free_mib )); then
    echo "GPU ${cuda_device} has ${free_mib} MiB free; pruning requires ${prune_min_free_mib} MiB." >&2
    return 3
  fi
}

run_name_for_source() {
  local source="$1"
  printf '%s_tamp_%s_%s_s%s_seed%s' \
    "${model_name}" "${mode}" "${source}" "${safe_sparsity}" "${seed}"
}

model_is_complete() {
  local source="$1"
  local output_dir="$2"
  "${python_bin}" "${model_checker}" \
    --base-model "${model_path}" \
    --pruned-model "${output_dir}" \
    --mode "${mode}" \
    --target-sparsity "${sparsity_ratio}" \
    --expected-task "${source}" \
    --expected-samples "${nsamples}" >/dev/null 2>&1
}

verify_saved_model() {
  local source="$1"
  local output_dir="$2"
  "${python_bin}" "${model_checker}" \
    --base-model "${model_path}" \
    --pruned-model "${output_dir}" \
    --mode "${mode}" \
    --target-sparsity "${sparsity_ratio}" \
    --expected-task "${source}" \
    --expected-samples "${nsamples}"
}

eval_command_for() {
  local benchmark="$1"
  local output_dir="$2"
  local benchmark_output="$3"
  case "${benchmark}" in
    mmbench)
      command=(
        bash "${eval_mmbench}" "${output_dir}" llava "${benchmark_output}"
      )
      ;;
    okvqa)
      command=(
        bash "${eval_okvqa}" "${output_dir}" llava "${benchmark_output}"
      )
      ;;
    mmmu)
      command=(
        bash "${eval_mmmu}" "${output_dir}" llava "${benchmark_output}"
      )
      ;;
    mathvista)
      command=(
        bash "${eval_mathvista}" "${output_dir}" llava "${benchmark_output}"
      )
      ;;
  esac
}

eval_is_complete() {
  local output_dir="$1"
  PYTHONPATH="${project_dir}${PYTHONPATH:+:${PYTHONPATH}}" "${python_bin}" -m disjoint_eval verify --output "${output_dir}" >/dev/null 2>&1 || return 1
  [[ -d "${output_dir}" ]] || return 1
  local results_count samples_count
  results_count="$(
    find "${output_dir}" -type f -name '*results*.json' | wc -l
  )"
  samples_count="$(
    find "${output_dir}" -type f -name '*samples*.jsonl' | wc -l
  )"
  (( results_count >= 1 && samples_count >= 1 ))
}

echo "TAMP mode:             ${mode} (${mode_label})"
echo "Calibration sources:  ${sources[*]}"
echo "Benchmarks per model: ${evals}"
echo "Expected models:      ${#sources[@]}"
echo "Expected evaluations: $((${#sources[@]} * $(wc -w <<< "${evals}")))"
echo "GPU:                  ${cuda_device}"
echo "Sparsity:             ${sparsity_ratio}, DAS layer-adaptive, LLM only"
if [[ -n "${eval_limit}" ]]; then
  echo "Evaluation limit:     ${eval_limit}"
fi

for source in "${sources[@]}"; do
  run_name="$(run_name_for_source "${source}")"
  output_dir="${results_dir}/${run_name}"
  log_file="${log_dir}/${run_name}.log"
  if [[ "${mode}" == "joint" ]]; then
    data_path="${calib_dir}/${source}_calibration_sharegpt4v.json"
    task_split_path="${calib_dir}/${source}_task_split.json"
  else
    data_path="${text_data}"
    task_split_path="${text_split}"
  fi

  prune_command=(
    "${python_bin}" "${evaluate_py}"
    --model_path "${model_path}"
    --conv_mode llava_llama_3
    --data_path "${data_path}"
    --task_split_path "${task_split_path}"
    --task_name "${source}"
    --calibration_modality "${calibration_modality}"
    --seed "${seed}"
    --nsamples "${nsamples}"
    --sample_select random
    --llm_sparsity_ratio "${sparsity_ratio}"
    --vit_sparsity_ratio 0
    --sparsity_type unstructured
    --prune_method tamp
    --save_model "${output_dir}"
  )
  if [[ "${mode}" == "joint" ]]; then
    prune_command+=(--image_folder "${image_root}")
  fi

  echo
  echo "===== ${mode} TAMP calibration: ${source} ====="
  echo "Saved model: ${output_dir}"
  echo "Prune log:   ${log_file}"
  print_command "${prune_command[@]}"

  if [[ "${dry_run}" != "1" ]]; then
    if [[ "${run_prune}" == "1" ]]; then
      if model_is_complete "${source}" "${output_dir}" &&
         [[ "${skip_completed}" == "1" ]]; then
        echo "Complete pruned model already exists; skipping prune."
      else
        if [[ -e "${output_dir}" && "${overwrite}" != "1" ]]; then
          echo "Pruned model output already exists or is incomplete: ${output_dir}" >&2
          echo "Set TAMP_MATRIX_OVERWRITE=1 only if reuse is intentional." >&2
          exit 2
        fi
        require_prune_memory
        mkdir -p "${results_dir}" "${log_dir}"
        cd "${project_dir}"
        "${prune_command[@]}" 2>&1 | tee "${log_file}"
      fi
    else
      echo "Prune skipped; validating existing model."
    fi
    verify_saved_model "${source}" "${output_dir}"
  fi

  if [[ "${run_eval}" != "1" ]]; then
    continue
  fi
  for benchmark in ${evals}; do
    benchmark_output="${eval_root}/${run_name}/${benchmark}"
    eval_command_for "${benchmark}" "${output_dir}" "${benchmark_output}"
    echo
    echo "Eval ${source} -> ${benchmark}"
    echo "Output: ${benchmark_output}"
    print_command "${command[@]}"

    if [[ "${dry_run}" == "1" ]]; then
      continue
    fi
    if eval_is_complete "${benchmark_output}" &&
       [[ "${skip_completed}" == "1" ]]; then
      echo "Complete evaluation output already exists; skipping eval."
      continue
    fi
    if [[ -d "${benchmark_output}" ]] &&
       find "${benchmark_output}" -mindepth 1 -print -quit | grep -q . &&
       [[ "${overwrite}" != "1" ]]; then
      echo "Evaluation output exists but is incomplete: ${benchmark_output}" >&2
      echo "Set TAMP_MATRIX_OVERWRITE=1 only if reuse is intentional." >&2
      exit 2
    fi
    mkdir -p "${benchmark_output}"
    "${command[@]}" 2>&1 | tee "${benchmark_output}/run.log"
    if ! eval_is_complete "${benchmark_output}"; then
      echo "Evaluation output is incomplete: ${benchmark_output}" >&2
      exit 2
    fi
  done
done

if [[ "${dry_run}" == "1" ]]; then
  echo
  echo "TAMP ${mode} dry-run complete; pruning/eval were not started."
else
  echo
  echo "TAMP ${mode} four-calibration pruning and evaluation completed."
fi
