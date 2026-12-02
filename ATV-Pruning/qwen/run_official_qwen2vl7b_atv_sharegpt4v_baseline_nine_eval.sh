#!/usr/bin/env bash
set -Eeuo pipefail

repo_dir="${ATV_OFFICIAL_REPO:-/private/workspace/hycui/project/ATV-Pruning}"
python_bin="${ATV_OFFICIAL_PYTHON:-/private/workspace/hycui/envs/qwen2vl/bin/python}"
base_model="${ATV_OFFICIAL_BASE_MODEL:-/private/workspace/hycui/model/Qwen2-VL-7B-Instruct}"
runtime="${ATV_OFFICIAL_RUNTIME:-/private/workspace/hycui/mfs/qwen_atv_official_sharegpt4v_experiment}"
data_path="${ATV_OFFICIAL_DATA_PATH:-${runtime}/llava_next_raw_format_processed.json}"
task_split="${ATV_OFFICIAL_TASK_SPLIT:-${runtime}/task_split.json}"
image_root="${ATV_OFFICIAL_IMAGE_ROOT:-/private/workspace/hycui/mfs/LLaVA-NeXT-Data/llava_next_raw_format}"
selection_cache="${ATV_OFFICIAL_SELECTION_CACHE:-${runtime}/official_atv_selection_seed21.json}"
model_dir="${ATV_OFFICIAL_BASELINE_MODEL:-/private/workspace/hycui/model/qwen2vl7b_atv_official_sharegpt4v_s0p6_seed21}"
partial_model="${model_dir}.incomplete"
result_root="${ATV_OFFICIAL_BASELINE_RESULTS:-/private/workspace/hycui/project/ATV-Pruning/results/qwen2vl7b_atv_official_sharegpt4v_s0p6_seed21}"
eval_runner="${ATV_OFFICIAL_EVAL_RUNNER:-/private/workspace/hycui/mfs/atv_official_eval_v04/run_atv_official_qwen_eval_v04.sh}"
gpu="${ATV_OFFICIAL_BASELINE_GPU:-0}"
status_path="${runtime}/baseline.status"
summary_path="${runtime}/baseline_nine_eval_summary.json"

mkdir -p "${runtime}" "$(dirname "${model_dir}")" "${result_root}"

set_status() {
  printf '%s %s\n' "$(date -Is)" "$1" >"${status_path}.tmp"
  mv "${status_path}.tmp" "${status_path}"
}

on_error() {
  local code=$?
  set_status "FAILED exit=${code} line=${BASH_LINENO[0]}"
  exit "${code}"
}
trap on_error ERR

require_file() {
  [[ -f "$1" ]] || {
    echo "Missing required file: $1" >&2
    return 2
  }
}

verify_model() {
  local path=$1
  "${python_bin}" "${repo_dir}/qwen/check_qwen2vl_pruned_model.py" \
    --base-model "${base_model}" \
    --pruned-model "${path}" \
    --method atv \
    --calibration-modality multimodal \
    --expected-task sharegpt4v \
    --expected-samples 128 \
    --target-sparsity 0.6
}

require_file "${repo_dir}/qwen/prune.py"
require_file "${repo_dir}/qwen/check_qwen2vl_pruned_model.py"
require_file "${repo_dir}/qwen/verify_official_qwen_atv_nine_eval.py"
require_file "${data_path}"
require_file "${task_split}"
require_file "${base_model}/config.json"
require_file "${eval_runner}"

if [[ -d "${model_dir}" ]]; then
  set_status "VERIFY_EXISTING_BASELINE_MODEL"
  verify_model "${model_dir}"
else
  if [[ -e "${partial_model}" ]]; then
    echo "Refusing to overwrite incomplete baseline model: ${partial_model}" >&2
    exit 3
  fi
  set_status "PRUNE_OFFICIAL_MULTIMODAL_ATV"
  (
    cd "${repo_dir}"
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export PYTHONUNBUFFERED=1
    export PYTHONPATH="${repo_dir}${PYTHONPATH:+:${PYTHONPATH}}"
    "${python_bin}" -m qwen.prune \
      --model qwen2-vl-7b \
      --model_path "${base_model}" \
      --data_path "${data_path}" \
      --task_split_path "${task_split}" \
      --task_name sharegpt4v \
      --image_folder "${image_root}" \
      --seed 21 \
      --nsamples 128 \
      --sample_select random \
      --sparsity_ratio 0.6 \
      --sparsity_type unstructured \
      --prune_method atv \
      --alpha 1 \
      --calibration_modality multimodal \
      --atv_selection_cache_out "${selection_cache}" \
      --save_model "${partial_model}"
  )
  set_status "VERIFY_NEW_BASELINE_MODEL"
  verify_model "${partial_model}"
  mv "${partial_model}" "${model_dir}"
fi

if "${python_bin}" "${repo_dir}/qwen/verify_official_qwen_atv_nine_eval.py" \
    --result-root "${result_root}" \
    --summary-out "${summary_path}" >/dev/null 2>&1; then
  echo "Baseline nine-eval artifacts already complete; reusing ${result_root}"
else
  set_status "EVAL_BASELINE_NINE_TASKS"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export HF_HUB_OFFLINE=1
    export HF_DATASETS_OFFLINE=1
    export PYTHONUNBUFFERED=1
    MODEL_PATH="${model_dir}" \
    OUTPUT_PATH="${result_root}" \
    RUN_NAME="qwen2vl7b_atv_official_sharegpt4v_s0p6_seed21" \
      bash "${eval_runner}"
  )
fi

set_status "VERIFY_BASELINE_NINE_EVAL"
"${python_bin}" "${repo_dir}/qwen/verify_official_qwen_atv_nine_eval.py" \
  --result-root "${result_root}" \
  --summary-out "${summary_path}"
set_status "COMPLETE"
trap - ERR
echo "Official Qwen2-VL ATV baseline prune + nine evals: COMPLETE"
