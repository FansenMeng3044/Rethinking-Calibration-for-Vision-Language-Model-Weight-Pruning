#!/usr/bin/env bash
export CALIBRATION_PARTITION_MANIFEST="${CALIBRATION_PARTITION_MANIFEST:-/private/workspace/hycui/mfs/calibration_partitions_20261202_v2/partitions.json}"
set -Eeuo pipefail

project_dir="${TAMP_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
python_bin="${TAMP_PYTHON:-/private/workspace/hycui/envs/tamp/bin/python}"
dataset_root="${project_dir}/MMMU_single_image"
task_dir="${project_dir}/lmms_tasks/mmmu_local"
preflight_py="${task_dir}/check_mmmu_local.py"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 MODEL_PATH [llava|qwen2_vl] [OUTPUT_DIR]" >&2
  exit 2
fi

model_path="$1"
model_adapter="${2:-llava}"
model_name="$(basename "${model_path%/}")"
output_dir="${3:-${project_dir}/results/mmmu_val_local/${model_name}}"

if [[ ! -x "${python_bin}" ]]; then
  echo "Evaluation Python is not executable: ${python_bin}" >&2
  exit 2
fi
if [[ ! -f "${preflight_py}" ]]; then
  echo "MMMU preflight script not found: ${preflight_py}" >&2
  exit 2
fi
if [[ ! -f "${task_dir}/mmmu_val_local.yaml" ]]; then
  echo "MMMU task definition not found under: ${task_dir}" >&2
  exit 2
fi

case "${model_adapter}" in
  llava)
    model_args="pretrained=${model_path},conv_template=llava_llama_3,device_map=cuda:0"
    ;;
  qwen2_vl)
    model_args="pretrained=${model_path}"
    ;;
  *)
    echo "Unsupported adapter: ${model_adapter}; use llava or qwen2_vl" >&2
    exit 2
    ;;
esac

"${python_bin}" "${preflight_py}" \
  --dataset-root "${dataset_root}" \
  --model-path "${model_path}"

gpu_id="${TAMP_EVAL_CUDA_DEVICE:-0}"
min_free_mib="${TAMP_EVAL_MIN_FREE_MIB:-24000}"
if command -v nvidia-smi >/dev/null 2>&1; then
  free_mib="$(
    nvidia-smi --id="${gpu_id}" --query-gpu=memory.free \
      --format=csv,noheader,nounits | head -n 1 | tr -d ' '
  )"
  if [[ "${free_mib}" =~ ^[0-9]+$ ]] && (( free_mib < min_free_mib )); then
    echo "GPU ${gpu_id} has only ${free_mib} MiB free; need at least ${min_free_mib} MiB." >&2
    exit 3
  fi
fi

cache_root="${TAMP_EVAL_CACHE_DIR:-/tmp/hycui_lmms_eval_cache}"
export CUDA_VISIBLE_DEVICES="${gpu_id}"
export PYTHONPATH="${project_dir}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-${cache_root}/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${cache_root}/datasets}"
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cmd=(
  "${python_bin}" -m disjoint_eval
  --model "${model_adapter}"
  --model_args "${model_args}"
  --tasks mmmu_val_local
  --include_path "${task_dir}"
  --batch_size 1
  --log_samples
  --log_samples_suffix "${model_name}"
  --output_path "${output_dir}"
)

if [[ -n "${TAMP_EVAL_LIMIT:-}" ]]; then
  cmd+=(--limit "${TAMP_EVAL_LIMIT}")
fi

mkdir -p "${output_dir}" "${HF_HOME}" "${HF_DATASETS_CACHE}"
cd "${project_dir}"
echo "Task:         mmmu_val_local"
echo "Dataset:      ${dataset_root} (30 subjects, validation split)"
echo "Model:        ${model_path}"
echo "GPU:          ${gpu_id}"
echo "Output:       ${output_dir}"
exec "${cmd[@]}"
