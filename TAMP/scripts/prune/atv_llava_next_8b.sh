#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Run uniform ATV-Pruning on the LLaVA-NeXT 8B language backbone.

Usage:
  bash scripts/prune/atv_llava_next_8b.sh \
    [CALIBRATION] [SPARSITY_RATIO] [ALPHA] [SPARSITY_TYPE]

Defaults:
  CALIBRATION=mmbench
  SPARSITY_RATIO=0.5
  ALPHA=1.0
  SPARSITY_TYPE=unstructured

Environment overrides:
  ATV_PROJECT_DIR       TAMP checkout
  ATV_PYTHON            TAMP conda Python
  ATV_MODEL_PATH        dense LLaVA-NeXT 8B model
  ATV_CALIB_DIR         converted ShareGPT4V calibration directory
  ATV_IMAGE_ROOT        calibration image root
  ATV_RESULTS_DIR       output model parent
  ATV_LOG_DIR           log directory
  ATV_CUDA_DEVICE       physical GPU index (default: 0)
  ATV_NSAMPLES          calibration sample count (default: 128)
  ATV_SEED              random seed (default: 42)
  ATV_MIN_FREE_MIB      minimum free GPU memory (default: 42000)
  ATV_DRY_RUN=1         validate and print the command only
  ATV_OVERWRITE=1       allow an existing output directory
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

calibration="${1:-mmbench}"
sparsity_ratio="${2:-0.5}"
alpha="${3:-1.0}"
sparsity_type="${4:-unstructured}"

project_dir="${ATV_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
python_bin="${ATV_PYTHON:-/private/workspace/hycui/envs/tamp/bin/python}"
model_path="${ATV_MODEL_PATH:-/private/workspace/hycui/model/llama3-llava-next-8b}"
calib_dir="${ATV_CALIB_DIR:-/private/workspace/hycui/mfs/calibration_sharegpt4v}"
image_root="${ATV_IMAGE_ROOT:-/private/workspace/hycui/mfs}"
results_dir="${ATV_RESULTS_DIR:-/private/workspace/hycui/model/atv_pruned}"
log_dir="${ATV_LOG_DIR:-/private/workspace/hycui/mfs/atv_logs}"
cuda_device="${ATV_CUDA_DEVICE:-0}"
nsamples="${ATV_NSAMPLES:-128}"
seed="${ATV_SEED:-42}"
min_free_mib="${ATV_MIN_FREE_MIB:-42000}"
dry_run="${ATV_DRY_RUN:-0}"
overwrite="${ATV_OVERWRITE:-0}"

case "${sparsity_type}" in
  unstructured|4:8|2:4) ;;
  *)
    echo "Unsupported sparsity type: ${sparsity_type}" >&2
    exit 2
    ;;
esac

if ! awk -v value="${sparsity_ratio}" \
  'BEGIN { exit !(value > 0 && value < 1) }'; then
  echo "SPARSITY_RATIO must be strictly between 0 and 1." >&2
  exit 2
fi
if ! awk -v value="${alpha}" \
  'BEGIN { exit !(value >= 0 && value + 0 == value) }'; then
  echo "ALPHA must be finite and non-negative." >&2
  exit 2
fi
if [[ "${sparsity_type}" != "unstructured" && "${sparsity_ratio}" != "0.5" ]]; then
  echo "4:8 and 2:4 sparsity require SPARSITY_RATIO=0.5." >&2
  exit 2
fi
if ! [[ "${nsamples}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ATV_NSAMPLES must be a positive integer." >&2
  exit 2
fi

data_path="${calib_dir}/${calibration}_calibration_sharegpt4v.json"
task_split_path="${calib_dir}/${calibration}_task_split.json"
safe_alpha="${alpha//./p}"
safe_sparsity="${sparsity_ratio//./p}"
safe_type="${sparsity_type//:/x}"
model_name="$(basename "${model_path%/}")"
run_name="${model_name}_atv_${calibration}_a${safe_alpha}_s${safe_sparsity}_${safe_type}_seed${seed}"
output_dir="${results_dir}/${run_name}"
log_file="${log_dir}/${run_name}.log"
preflight="${project_dir}/scripts/prune/check_atv_llava_next_8b.py"

[[ -x "${python_bin}" ]] || {
  echo "TAMP Python is not executable: ${python_bin}" >&2
  exit 2
}
[[ -f "${project_dir}/llava/evaluate.py" ]] || {
  echo "TAMP evaluate.py not found under: ${project_dir}" >&2
  exit 2
}
[[ -f "${preflight}" ]] || {
  echo "ATV preflight script not found: ${preflight}" >&2
  exit 2
}

export PYTHONPATH="${project_dir}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES="${cuda_device}"
export TOKENIZERS_PARALLELISM=false

"${python_bin}" "${preflight}" \
  --project-dir "${project_dir}" \
  --model-path "${model_path}" \
  --data-path "${data_path}" \
  --task-split-path "${task_split_path}" \
  --task-name "${calibration}" \
  --image-folder "${image_root}" \
  --nsamples "${nsamples}"

if command -v nvidia-smi >/dev/null 2>&1; then
  free_mib="$(
    nvidia-smi --id="${cuda_device}" --query-gpu=memory.free \
      --format=csv,noheader,nounits | head -n 1 | tr -d ' '
  )"
  if [[ "${free_mib}" =~ ^[0-9]+$ ]] && (( free_mib < min_free_mib )); then
    echo "GPU ${cuda_device} has ${free_mib} MiB free; need ${min_free_mib} MiB." >&2
    exit 3
  fi
fi

if [[ -e "${output_dir}" && "${overwrite}" != "1" ]]; then
  echo "Output already exists: ${output_dir}" >&2
  echo "Set ATV_OVERWRITE=1 only if overwriting is intentional." >&2
  exit 2
fi

command=(
  "${python_bin}" "${project_dir}/llava/evaluate.py"
  --model_path "${model_path}"
  --conv_mode llava_llama_3
  --data_path "${data_path}"
  --task_split_path "${task_split_path}"
  --task_name "${calibration}"
  --image_folder "${image_root}"
  --seed "${seed}"
  --nsamples "${nsamples}"
  --llm_sparsity_ratio "${sparsity_ratio}"
  --vit_sparsity_ratio 0
  --sparsity_type "${sparsity_type}"
  --sparsity_ratio_granularity none
  --prune_method atv
  --alpha "${alpha}"
  --save_model "${output_dir}"
)

echo "Environment:  ${python_bin}"
echo "Model:        ${model_path}"
echo "Calibration:  ${calibration} (${data_path})"
echo "ATV alpha:    ${alpha}"
echo "Sparsity:     ${sparsity_ratio} (${sparsity_type}, uniform)"
echo "GPU:          ${cuda_device}"
echo "Output:       ${output_dir}"
echo "Log:          ${log_file}"
printf 'Command:      '
printf '%q ' "${command[@]}"
printf '\n'

if [[ "${dry_run}" == "1" ]]; then
  echo "ATV dry-run complete; pruning was not started."
  exit 0
fi

mkdir -p "${results_dir}" "${log_dir}"
cd "${project_dir}"
"${command[@]}" 2>&1 | tee "${log_file}"
