#!/usr/bin/env bash
set -Eeuo pipefail

repo_dir="${QWEN_FROZEN_REPO:-/private/workspace/hycui/project/ATV-Pruning}"
python_bin="${QWEN_FROZEN_PYTHON:-/private/workspace/hycui/envs/qwen2vl/bin/python}"
base_model="${QWEN_FROZEN_BASE_MODEL:-/private/workspace/hycui/model/Qwen2-VL-7B-Instruct}"
image_root="${QWEN_FROZEN_IMAGE_ROOT:-/private/workspace/hycui/mfs}"
generated_root="${QWEN_FROZEN_GENERATED_ROOT:-${image_root}/qwen2vl7b_image_hint_calibration}"
cache_root="${QWEN_FROZEN_CACHE_ROOT:-${image_root}/qwen2vl7b_atv_selection_cache}"
output_root="${QWEN_FROZEN_OUTPUT_ROOT:-/private/workspace/hycui/model/qwen2vl7b_atv_sameimage_hints_frozen_pruned}"
sources="${QWEN_FROZEN_SOURCES:-mathvista mmbench mmmu okvqa}"
cuda_device="${QWEN_FROZEN_CUDA_DEVICE:-0}"
seed="${QWEN_FROZEN_SEED:-42}"
generation_seed="${QWEN_FROZEN_GENERATION_SEED:-20260730}"
nsamples="${QWEN_FROZEN_NSAMPLES:-128}"
multimodal_weight="${QWEN_FROZEN_MULTIMODAL_WEIGHT:-0.5}"
sparsity_ratio="${QWEN_FROZEN_SPARSITY:-0.5}"
alpha="${QWEN_FROZEN_ALPHA:-1}"
dry_run="${QWEN_FROZEN_DRY_RUN:-0}"

declare -A data_paths=(
  [mathvista]="${image_root}/calibration_sharegpt4v/mathvista_calibration_sharegpt4v.json"
  [mmbench]="${image_root}/calibration_sharegpt4v/mmbench_calibration_sharegpt4v.json"
  [mmmu]="${image_root}/calibration_sharegpt4v/mmmu_calibration_sharegpt4v.json"
  [okvqa]="${image_root}/calibration_sharegpt4v/okvqa_calibration_sharegpt4v.json"
)
declare -A split_paths=(
  [mathvista]="${image_root}/calibration_sharegpt4v/mathvista_task_split.json"
  [mmbench]="${image_root}/calibration_sharegpt4v/mmbench_task_split.json"
  [mmmu]="${image_root}/calibration_sharegpt4v/mmmu_task_split.json"
  [okvqa]="${image_root}/calibration_sharegpt4v/okvqa_task_split.json"
)

require_file() {
  [[ -f "$1" ]] || {
    echo "Missing required file: $1" >&2
    exit 2
  }
}

has_model_weights() {
  [[ -f "$1/config.json" ]] &&
    find "$1" -maxdepth 1 -type f -name '*.safetensors' | grep -q .
}

require_file "${repo_dir}/qwen/prune.py"
require_file "${repo_dir}/qwen/activation_aware_pruner.py"
require_file "${repo_dir}/qwen/generate_qwen2vl_image_hint_calibration.py"
require_file "${base_model}/config.json"
require_file "${python_bin}"
mkdir -p "${generated_root}" "${cache_root}" "${output_root}"

for source in ${sources}; do
  if [[ -z "${data_paths[${source}]+x}" ]]; then
    echo "Unsupported calibration source: ${source}" >&2
    exit 2
  fi
  require_file "${data_paths[${source}]}"
  require_file "${split_paths[${source}]}"

  generated_data="${generated_root}/qwen2vl7b_${source}_image_hints_v17_n${nsamples}_sampleseed${seed}_genseed${generation_seed}.json"
  generated_split="${generated_root}/qwen2vl7b_${source}_image_hints_v17_n${nsamples}_sampleseed${seed}_genseed${generation_seed}_task_split.json"
  cache_path="${cache_root}/qwen2vl7b_atv_${source}_a${alpha}_n${nsamples}_seed${seed}.json"
  run_name="qwen2-vl-7b_atv_sameimage_hints_frozen_${source}_mmw${multimodal_weight}_s${sparsity_ratio}_seed${seed}"
  output_dir="${output_root}/${run_name}"

  if [[ ! -f "${generated_data}" ]]; then
    generation_cmd=(
      "${python_bin}" "${repo_dir}/qwen/generate_qwen2vl_image_hint_calibration.py"
      --model_path "${base_model}"
      --data_path "${data_paths[${source}]}"
      --task_split_path "${split_paths[${source}]}"
      --task_name "${source}"
      --image_folder "${image_root}"
      --output_path "${generated_data}"
      --nsamples "${nsamples}"
      --sample_seed "${seed}"
      --generation_seed "${generation_seed}"
      --sample_select random
      --revision_passes 1
    )
    echo "[${source}/image-hints] CUDA_VISIBLE_DEVICES=${cuda_device} ${generation_cmd[*]}"
    if [[ "${dry_run}" != "1" ]]; then
      CUDA_VISIBLE_DEVICES="${cuda_device}" PYTHONUNBUFFERED=1 "${generation_cmd[@]}"
    fi
  else
    echo "[${source}/image-hints] reuse: ${generated_data}"
  fi

  if [[ "${dry_run}" != "1" ]]; then
    require_file "${generated_data}"
    require_file "${generated_split}"
  fi

  if [[ ! -f "${cache_path}" ]]; then
    cache_cmd=(
      "${python_bin}" -m qwen.prune
      --model qwen2-vl-7b
      --model_path "${base_model}"
      --data_path "${data_paths[${source}]}"
      --task_split_path "${split_paths[${source}]}"
      --task_name "${source}"
      --image_folder "${image_root}"
      --seed "${seed}"
      --nsamples "${nsamples}"
      --sample_select random
      --sparsity_ratio "${sparsity_ratio}"
      --sparsity_type unstructured
      --prune_method atv
      --alpha "${alpha}"
      --calibration_modality multimodal
      --atv_selection_cache_out "${cache_path}"
    )
    echo "[${source}/official-selection-cache] CUDA_VISIBLE_DEVICES=${cuda_device} ${cache_cmd[*]}"
    if [[ "${dry_run}" != "1" ]]; then
      (
        cd "${repo_dir}"
        export CUDA_VISIBLE_DEVICES="${cuda_device}"
        export PYTHONUNBUFFERED=1
        export PYTHONPATH="${repo_dir}${PYTHONPATH:+:${PYTHONPATH}}"
        "${cache_cmd[@]}"
      )
    fi
  else
    echo "[${source}/official-selection-cache] reuse: ${cache_path}"
  fi

  if has_model_weights "${output_dir}"; then
    echo "[${source}/mixed-frozen] model already complete, skip: ${output_dir}"
    continue
  fi
  if [[ -e "${output_dir}" ]]; then
    echo "Refusing to overwrite incomplete output: ${output_dir}" >&2
    exit 3
  fi

  mixed_cmd=(
    "${python_bin}" -m qwen.prune
    --model qwen2-vl-7b
    --model_path "${base_model}"
    --data_path "${data_paths[${source}]}"
    --task_split_path "${split_paths[${source}]}"
    --task_name "${source}"
    --image_folder "${image_root}"
    --seed "${seed}"
    --nsamples "${nsamples}"
    --sample_select random
    --sparsity_ratio "${sparsity_ratio}"
    --sparsity_type unstructured
    --prune_method atv
    --alpha "${alpha}"
    --calibration_modality mixed_frozen
    --text_data_path "${generated_data}"
    --text_task_split_path "${generated_split}"
    --text_task_name self_generated
    --text_stream_kind same_image_hints
    --text_nsamples "${nsamples}"
    --atv_multimodal_weight "${multimodal_weight}"
    --atv_selection_cache_in "${cache_path}"
    --save_model "${output_dir}"
  )
  echo "[${source}/mixed-frozen] CUDA_VISIBLE_DEVICES=${cuda_device} ${mixed_cmd[*]}"
  if [[ "${dry_run}" != "1" ]]; then
    (
      cd "${repo_dir}"
      export CUDA_VISIBLE_DEVICES="${cuda_device}"
      export PYTHONUNBUFFERED=1
      export PYTHONPATH="${repo_dir}${PYTHONPATH:+:${PYTHONPATH}}"
      "${mixed_cmd[@]}"
    )
  fi
done

echo "Qwen2-VL official ATV + same-image hints frozen-selection run completed."
