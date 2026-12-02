#!/usr/bin/env bash
export CALIBRATION_PARTITION_MANIFEST="${CALIBRATION_PARTITION_MANIFEST:-/private/workspace/hycui/mfs/calibration_partitions_20261202_v2/partitions.json}"
set -Eeuo pipefail

project_dir="${TAMP_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
python_bin="${TAMP_PYTHON:-/private/workspace/hycui/envs/tamp/bin/python}"
dataset_file="${TAMP_OKVQA_FILE:-/private/workspace/hycui/mfs/okvqa/okvqa_val2014_local.jsonl}"
task_dir="${project_dir}/lmms_tasks/okvqa_local"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 MODEL_PATH [llava|qwen2_vl] [OUTPUT_DIR]" >&2
  exit 2
fi

model_path="$1"
model_adapter="${2:-llava}"
model_name="$(basename "${model_path%/}")"
output_dir="${3:-${project_dir}/results/okvqa_val2014_local/${model_name}}"

if [[ ! -f "${dataset_file}" ]]; then
  echo "OK-VQA local data not found: ${dataset_file}" >&2
  echo "Run ${task_dir}/prepare_okvqa_local.py first." >&2
  exit 2
fi
if [[ ! -f "${model_path}/config.json" ]]; then
  echo "Model config not found: ${model_path}/config.json" >&2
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

export CUDA_VISIBLE_DEVICES="${gpu_id}"
export PYTHONPATH="${project_dir}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

cmd=(
  "${python_bin}" -m disjoint_eval
  --model "${model_adapter}"
  --model_args "${model_args}"
  --tasks okvqa_val2014_local
  --include_path "${task_dir}"
  --batch_size 1
  --log_samples
  --log_samples_suffix "${model_name}"
  --output_path "${output_dir}"
)

if [[ -n "${TAMP_EVAL_LIMIT:-}" ]]; then
  cmd+=(--limit "${TAMP_EVAL_LIMIT}")
fi

mkdir -p "${output_dir}"
cd "${project_dir}"
exec "${cmd[@]}"
