#!/usr/bin/env bash
export CALIBRATION_PARTITION_MANIFEST="${CALIBRATION_PARTITION_MANIFEST:-/private/workspace/hycui/mfs/calibration_partitions_20261202_v2/partitions.json}"
set -Eeuo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 {atv|tamp}" >&2
  exit 2
fi

method="$1"
case "${method}" in
  atv|tamp) ;;
  *)
    echo "Unsupported method: ${method}; use atv or tamp" >&2
    exit 2
    ;;
esac
calibration_modality="${QWEN_MATRIX_CALIBRATION_MODALITY:-multimodal}"
case "${calibration_modality}" in
  multimodal|text) ;;
  *)
    echo "Unsupported calibration modality: ${calibration_modality}; use multimodal or text" >&2
    exit 2
    ;;
esac
repo_dir="${QWEN_MATRIX_ATV_REPO:-/private/workspace/hycui/project/ATV-Pruning}"
tamp_project_dir="${QWEN_MATRIX_TAMP_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
lmms_eval_source_dir="${QWEN_MATRIX_LMMS_EVAL_SOURCE_DIR:-/private/workspace/hycui/project/lmms-eval-official}"
python_bin="${QWEN_MATRIX_PYTHON:-/private/workspace/hycui/envs/qwen2vl/bin/python}"
base_model_path="${QWEN_MATRIX_BASE_MODEL_PATH:-/private/workspace/hycui/model/Qwen2-VL-7B-Instruct}"
image_root="${QWEN_MATRIX_IMAGE_ROOT:-/private/workspace/hycui/mfs}"
text_calibration_data="${QWEN_MATRIX_TEXT_CALIBRATION_DATA:-/private/workspace/hycui/mfs/calibration_answers_v1/four_calibration_qa_seed42.json}"
text_calibration_split="${QWEN_MATRIX_TEXT_CALIBRATION_SPLIT:-/private/workspace/hycui/mfs/calibration_answers_v1/four_calibration_qa_seed42_task_split.json}"
seed="${QWEN_MATRIX_SEED:-42}"
nsamples="${QWEN_MATRIX_NSAMPLES:-128}"
sparsity_ratio="${QWEN_MATRIX_SPARSITY:-0.5}"
sparsity_type="${QWEN_MATRIX_SPARSITY_TYPE:-unstructured}"
max_sparsity_per_layer="${QWEN_MATRIX_MAX_SPARSITY_PER_LAYER:-}"
alpha="${QWEN_MATRIX_ALPHA:-1}"
model_choice="${QWEN_MATRIX_MODEL:-qwen2-vl-7b}"
cuda_device="${QWEN_MATRIX_CUDA_DEVICE:-0}"
eval_cuda_device="${QWEN_MATRIX_EVAL_CUDA_DEVICE:-${cuda_device}}"
run_prune="${QWEN_MATRIX_RUN_PRUNE:-1}"
run_eval="${QWEN_MATRIX_RUN_EVAL:-1}"
dry_run="${QWEN_MATRIX_DRY_RUN:-0}"
overwrite="${QWEN_MATRIX_OVERWRITE:-0}"
evals="${QWEN_MATRIX_EVALS:-mmbench okvqa mmmu mathvista}"
eval_min_free_mib="${QWEN_MATRIX_EVAL_MIN_FREE_MIB:-24000}"
eval_cache_root="${QWEN_MATRIX_EVAL_CACHE_DIR:-/tmp/hycui_qwen_lmms_eval_cache}"

mmbench_file="${QWEN_MATRIX_MMBENCH_FILE:-${tamp_project_dir}/MMBench_eval/en/dev-00000-of-00001.parquet}"
okvqa_file="${QWEN_MATRIX_OKVQA_FILE:-${image_root}/okvqa/okvqa_val2014_local.jsonl}"
mmmu_dataset_root="${QWEN_MATRIX_MMMU_DATASET_ROOT:-${tamp_project_dir}/MMMU_single_image}"
mathvista_file="${QWEN_MATRIX_MATHVISTA_FILE:-${CALIBRATION_PARTITION_MANIFEST%/*}/evaluation/mathvista_parent.parquet}"
mathvista_annotation_file="${QWEN_MATRIX_MATHVISTA_ANNOTATION_FILE:-${CALIBRATION_PARTITION_MANIFEST}}"
mathvista_image_dir="${QWEN_MATRIX_MATHVISTA_IMAGE_DIR:-${image_root}/mathvista/images}"

if [[ "${method}" == "atv" && "${calibration_modality}" == "text" ]]; then
  output_root="${QWEN_ATV_TEXT_OUTPUT_ROOT:-/private/workspace/hycui/model/qwen2vl7b_atv_textonly_pruned_answers_v1}"
  result_root="${QWEN_ATV_TEXT_RESULT_ROOT:-${tamp_project_dir}/results/qwen2vl7b_atv_textonly_fourcalib}"
elif [[ "${method}" == "atv" ]]; then
  output_root="${QWEN_ATV_OUTPUT_ROOT:-/private/workspace/hycui/model/qwen2vl7b_atv_pruned_answers_v1}"
  result_root="${QWEN_ATV_RESULT_ROOT:-${tamp_project_dir}/results/qwen2vl7b_atv_fourcalib}"
elif [[ "${method}" == "tamp" && "${calibration_modality}" == "text" ]]; then
  output_root="${QWEN_TAMP_TEXT_OUTPUT_ROOT:-/private/workspace/hycui/model/qwen2vl7b_tamp_textonly_pruned_answers_v1}"
  result_root="${QWEN_TAMP_TEXT_RESULT_ROOT:-${tamp_project_dir}/results/qwen2vl7b_tamp_textonly_fourcalib}"
else
  output_root="${QWEN_TAMP_OUTPUT_ROOT:-/private/workspace/hycui/model/qwen2vl7b_tamp_pruned_answers_v1}"
  result_root="${QWEN_TAMP_RESULT_ROOT:-${tamp_project_dir}/results/qwen2vl7b_tamp_fourcalib}"
fi

if [[ "${method}" == "tamp" ]]; then
  if [[ -n "${max_sparsity_per_layer}" ]]; then
    effective_max_sparsity="${max_sparsity_per_layer}"
  else
    effective_max_sparsity="$(
      awk -v target="${sparsity_ratio}" \
        'BEGIN { value=target+0.1; if (value>1) value=1; printf "%.10g", value }'
    )"
  fi
else
  effective_max_sparsity=""
fi

checker="${repo_dir}/qwen/check_qwen2vl_pruned_model.py"
text_preflight="${repo_dir}/qwen/check_qwen2vl_text_calibration.py"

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
if [[ "${calibration_modality}" == "text" ]]; then
  for source in mathvista mmbench mmmu okvqa; do
    data_paths["${source}"]="${text_calibration_data}"
    split_paths["${source}"]="${text_calibration_split}"
  done
fi

safe_sparsity="${sparsity_ratio//./p}"
safe_alpha="${alpha//./p}"

run_name_for_source() {
  local source="$1"
  if [[ "${method}" == "atv" && "${calibration_modality}" == "text" ]]; then
    printf 'qwen2-vl-7b_atv_textonly_%s_s%s_%s_seed%s' \
      "${source}" "${safe_sparsity}" "${sparsity_type}" "${seed}"
  elif [[ "${method}" == "atv" ]]; then
    printf 'qwen2-vl-7b_atv_%s_a%s_s%s_%s_seed%s' \
      "${source}" "${safe_alpha}" "${safe_sparsity}" "${sparsity_type}" "${seed}"
  elif [[ "${method}" == "tamp" && "${calibration_modality}" == "text" ]]; then
    printf 'qwen2-vl-7b_tamp_textonly_%s_s%s_%s_seed%s' \
      "${source}" "${safe_sparsity}" "${sparsity_type}" "${seed}"
  else
    printf 'qwen2-vl-7b_tamp_%s_s%s_%s_seed%s' \
      "${source}" "${safe_sparsity}" "${sparsity_type}" "${seed}"
  fi
}

require_file() {
  local path="$1"
  [[ -f "${path}" ]] || {
    echo "Missing required file: ${path}" >&2
    exit 2
  }
}

require_dir() {
  local path="$1"
  [[ -d "${path}" ]] || {
    echo "Missing required directory: ${path}" >&2
    exit 2
  }
}

has_model_weights() {
  local path="$1"
  [[ -f "${path}/config.json" ]] && find "${path}" -maxdepth 1 -type f -name '*.safetensors' | grep -q .
}

has_eval_artifacts() {
  local path="$1"
  PYTHONPATH="${tamp_project_dir}${PYTHONPATH:+:${PYTHONPATH}}" "${python_bin}" -m disjoint_eval verify --output "${path}" >/dev/null 2>&1 || return 1
  find "${path}" -type f -name '*_results.json' ! -path '*/submissions/*' 2>/dev/null | grep -q . &&
    find "${path}" -type f \( -name '*samples*.jsonl' -o -name '*samples*.json' \) 2>/dev/null | grep -q .
}

qwen_eval_task_for() {
  local benchmark="$1"
  case "${benchmark}" in
    mmbench) printf 'mmbench_en_dev_local' ;;
    okvqa) printf 'okvqa_val2014_local' ;;
    mmmu) printf 'mmmu_val_local' ;;
    mathvista) printf 'mathvista_testmini_full_holdout' ;;
    *)
      echo "Unsupported eval benchmark: ${benchmark}" >&2
      exit 2
      ;;
  esac
}

qwen_eval_include_path_for() {
  local benchmark="$1"
  case "${benchmark}" in
    mmbench|mathvista) printf '%s/lmms_tasks' "${tamp_project_dir}" ;;
    okvqa) printf '%s/lmms_tasks/okvqa_local' "${tamp_project_dir}" ;;
    mmmu) printf '%s/lmms_tasks/mmmu_local' "${tamp_project_dir}" ;;
    *)
      echo "Unsupported eval benchmark: ${benchmark}" >&2
      exit 2
      ;;
  esac
}

prepare_mmbench_task_dir() {
  local task_dir="$1"
  cp "${tamp_project_dir}/lmms_tasks/mmbench_local_utils.py" "${task_dir}/"
  "${python_bin}" - \
    "${tamp_project_dir}/lmms_tasks/mmbench_en_dev_local.yaml" \
    "${task_dir}/mmbench_en_dev_local.yaml" \
    "${mmbench_file}" <<'PY'
from pathlib import Path
import sys

source, destination, dataset = map(Path, sys.argv[1:])
lines = source.read_text(encoding="utf-8").splitlines()
replaced = False
for index, line in enumerate(lines):
    if line.lstrip().startswith("dev:"):
        indent = line[: len(line) - len(line.lstrip())]
        lines[index] = f"{indent}dev: {dataset}"
        replaced = True
        break
if not replaced:
    raise SystemExit("MMBench task YAML has no dev data_files entry")
destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
}

preflight_eval_for() {
  local benchmark="$1"
  local output_dir="$2"
  case "${benchmark}" in
    mmbench)
      require_file "${mmbench_file}"
      require_file "${tamp_project_dir}/lmms_tasks/mmbench_en_dev_local.yaml"
      require_file "${tamp_project_dir}/lmms_tasks/mmbench_local_utils.py"
      ;;
    okvqa)
      require_file "${okvqa_file}"
      require_file "${tamp_project_dir}/lmms_tasks/okvqa_local/okvqa_val2014_local.yaml"
      require_file "${tamp_project_dir}/lmms_tasks/okvqa_local/okvqa_local_utils.py"
      ;;
    mmmu)
      require_dir "${mmmu_dataset_root}"
      require_file "${tamp_project_dir}/lmms_tasks/mmmu_local/mmmu_val_local.yaml"
      require_file "${tamp_project_dir}/lmms_tasks/mmmu_local/mmmu_local_utils.py"
      require_file "${tamp_project_dir}/lmms_tasks/mmmu_local/check_mmmu_local.py"
      if [[ "${dry_run}" != "1" ]]; then
        "${python_bin}" "${tamp_project_dir}/lmms_tasks/mmmu_local/check_mmmu_local.py" \
          --dataset-root "${mmmu_dataset_root}" \
          --model-path "${output_dir}"
      fi
      ;;
    mathvista)
      require_file "${mathvista_file}"
      require_file "${mathvista_annotation_file}"
      require_dir "${mathvista_image_dir}"
      require_file "${tamp_project_dir}/lmms_tasks/mathvista_testmini_full_holdout.yaml"
      require_file "${tamp_project_dir}/lmms_tasks/mathvista_local_utils.py"
      ;;
    *)
      echo "Unsupported eval benchmark: ${benchmark}" >&2
      exit 2
      ;;
  esac
}

check_eval_gpu_memory() {
  local gpu_id="$1"
  if command -v nvidia-smi >/dev/null 2>&1; then
    local free_mib
    free_mib="$(
      nvidia-smi --id="${gpu_id}" --query-gpu=memory.free \
        --format=csv,noheader,nounits | head -n 1 | tr -d ' '
    )"
    if [[ "${free_mib}" =~ ^[0-9]+$ ]] && (( free_mib < eval_min_free_mib )); then
      echo "GPU ${gpu_id} has only ${free_mib} MiB free; need at least ${eval_min_free_mib} MiB." >&2
      exit 3
    fi
  fi
}

write_metadata() {
  local output_dir="$1"
  local source="$2"
  "${python_bin}" - "${output_dir}/qwen_prune_run_metadata.json" <<PY
import json
import sys
from datetime import datetime, timezone
path = sys.argv[1]
if "${method}" == "atv":
    algorithm_variant = (
        "text-only zero-visual-token ablation"
        if "${calibration_modality}" == "text"
        else "official multimodal visual-token selection"
    )
    visual_token_selection = (
        "forced_zero"
        if "${calibration_modality}" == "text"
        else "topk_cosine_distance"
    )
    alpha_effective = "${calibration_modality}" != "text"
else:
    algorithm_variant = (
        "single-modality text reduction"
        if "${calibration_modality}" == "text"
        else "published multimodal AMIA + DAS"
    )
    visual_token_selection = None
    alpha_effective = False
metadata = {
    "method": "${method}",
    "calibration_modality": "${calibration_modality}",
    "algorithm_variant": algorithm_variant,
    "visual_token_selection": visual_token_selection,
    "alpha_effective": alpha_effective,
    "model": "${model_choice}",
    "base_model_path_for_validation": "${base_model_path}",
    "calibration_task": "${source}",
    "nsamples": int("${nsamples}"),
    "seed": int("${seed}"),
    "sparsity_ratio": float("${sparsity_ratio}"),
    "sparsity_type": "${sparsity_type}",
    "alpha": float("${alpha}"),
    "max_sparsity_per_layer": (
        float("${effective_max_sparsity}")
        if "${method}" == "tamp"
        else None
    ),
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
}
with open(path, "w", encoding="utf-8") as handle:
    json.dump(metadata, handle, ensure_ascii=False, indent=2)
    handle.write("\\n")
PY
}

run_prune_for_source() {
  local source="$1"
  local output_dir="$2"
  if has_model_weights "${output_dir}" && [[ "${overwrite}" != "1" ]]; then
    echo "[${method}/${source}] pruning already exists, skip: ${output_dir}"
    return
  fi

  if [[ -e "${output_dir}" && "${overwrite}" != "1" ]]; then
    echo "[${method}/${source}] output exists but is incomplete; set QWEN_MATRIX_OVERWRITE=1 or move it aside: ${output_dir}" >&2
    exit 3
  fi

  mkdir -p "${output_root}"
  local cmd=(
    "${python_bin}" -m qwen.prune
    --data_path "${data_paths[${source}]}"
    --task_split_path "${split_paths[${source}]}"
    --task_name "${source}"
    --image_folder "${image_root}"
    --seed "${seed}"
    --nsamples "${nsamples}"
    --sparsity_ratio "${sparsity_ratio}"
    --sparsity_type "${sparsity_type}"
    --prune_method "${method}"
    --save_model "${output_dir}"
    --model "${model_choice}"
    --model_path "${base_model_path}"
    --alpha "${alpha}"
    --calibration_modality "${calibration_modality}"
  )
  if [[ "${method}" == "tamp" ]]; then
    cmd+=(--max_sparsity_per_layer "${effective_max_sparsity}")
  fi

  echo "[${method}/${source}] prune command: CUDA_VISIBLE_DEVICES=${cuda_device} ${cmd[*]}"
  if [[ "${dry_run}" == "1" ]]; then
    return
  fi
  (
    cd "${repo_dir}"
    export CUDA_VISIBLE_DEVICES="${cuda_device}"
    export PYTHONPATH="${repo_dir}/qwen:${repo_dir}${PYTHONPATH:+:${PYTHONPATH}}"
    "${cmd[@]}"
  )
  write_metadata "${output_dir}" "${source}"
}

validate_model_for_source() {
  local source="$1"
  local output_dir="$2"
  local cmd=(
    "${python_bin}" "${checker}"
    --base-model "${base_model_path}"
    --pruned-model "${output_dir}"
    --method "${method}"
    --calibration-modality "${calibration_modality}"
    --expected-task "${source}"
    --expected-samples "${nsamples}"
    --target-sparsity "${sparsity_ratio}"
    --require-run-metadata
  )
  echo "[${method}/${source}] validate command: ${cmd[*]}"
  if [[ "${dry_run}" == "1" ]]; then
    return
  fi
  "${cmd[@]}"
}

run_eval_for_source() {
  local source="$1"
  local output_dir="$2"
  local run_name="$3"
  for benchmark in ${evals}; do
    local task_name
    task_name="$(qwen_eval_task_for "${benchmark}")"
    local include_path
    include_path="$(qwen_eval_include_path_for "${benchmark}")"
    local eval_output="${result_root}/${run_name}/${benchmark}"

    if has_eval_artifacts "${eval_output}"; then
      echo "[${method}/${source}/${benchmark}] eval already exists, skip: ${eval_output}"
      continue
    fi

    preflight_eval_for "${benchmark}" "${output_dir}"
    local tmp_task_dir=""
    if [[ "${benchmark}" == "mmbench" ]]; then
      tmp_task_dir="$(mktemp -d "${TMPDIR:-/tmp}/qwen-mmbench-task.XXXXXX")"
      prepare_mmbench_task_dir "${tmp_task_dir}"
      include_path="${tmp_task_dir}"
    fi

    local cmd=(
      "${python_bin}" -m disjoint_eval eval
      --model qwen2_vl
      --model_args "pretrained=${output_dir}"
      --tasks "${task_name}"
      --include_path "${include_path}"
      --batch_size 1
      --log_samples
      --log_samples_suffix "${run_name}"
      --output_path "${eval_output}"
    )
    if [[ -n "${QWEN_MATRIX_EVAL_LIMIT:-}" ]]; then
      cmd+=(--limit "${QWEN_MATRIX_EVAL_LIMIT}")
    elif [[ -n "${TAMP_EVAL_LIMIT:-}" ]]; then
      cmd+=(--limit "${TAMP_EVAL_LIMIT}")
    fi

    echo "[${method}/${source}/${benchmark}] eval command: CUDA_VISIBLE_DEVICES=${eval_cuda_device} PYTHONPATH=${lmms_eval_source_dir}:${tamp_project_dir} ${cmd[*]}"
    if [[ "${dry_run}" == "1" ]]; then
      [[ -z "${tmp_task_dir}" ]] || rm -rf -- "${tmp_task_dir}"
      continue
    fi
    check_eval_gpu_memory "${eval_cuda_device}"
    mkdir -p "${eval_output}" "${eval_cache_root}/huggingface" "${eval_cache_root}/datasets"
    (
      cd "${tamp_project_dir}"
      export CUDA_VISIBLE_DEVICES="${eval_cuda_device}"
      export PYTHONPATH="${lmms_eval_source_dir}:${tamp_project_dir}${PYTHONPATH:+:${PYTHONPATH}}"
      export HF_HOME="${HF_HOME:-${eval_cache_root}/huggingface}"
      export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${eval_cache_root}/datasets}"
      export HF_DATASETS_OFFLINE=1
      export HF_HUB_OFFLINE=1
      export TRANSFORMERS_OFFLINE=1
      export TAMP_MATHVISTA_IMAGE_DIR="${mathvista_image_dir}"
      "${cmd[@]}"
    )
    [[ -z "${tmp_task_dir}" ]] || rm -rf -- "${tmp_task_dir}"
  done
}

require_dir "${repo_dir}/qwen"
require_dir "${tamp_project_dir}/scripts/eval"
require_dir "${tamp_project_dir}/lmms_tasks"
require_dir "${lmms_eval_source_dir}/lmms_eval"
require_file "${repo_dir}/qwen/prune.py"
require_file "${repo_dir}/qwen/activation_aware_pruner.py"
require_file "${repo_dir}/qwen/data_loader.py"
require_file "${checker}"
require_file "${python_bin}"
require_file "${base_model_path}/config.json"

if [[ "${calibration_modality}" == "text" ]]; then
  require_file "${text_preflight}"
  require_file "${text_calibration_data}"
  require_file "${text_calibration_split}"
else
  for source in mathvista mmbench mmmu okvqa; do
    require_file "${data_paths[${source}]}"
    require_file "${split_paths[${source}]}"
  done
fi

mkdir -p "${output_root}" "${result_root}"

echo "Qwen2-VL ${method} four-calibration matrix"
echo "Repo:      ${repo_dir}"
echo "Python:    ${python_bin}"
echo "Base:      ${base_model_path}"
echo "lmms-eval: ${lmms_eval_source_dir}"
echo "Outputs:   ${output_root}"
echo "Results:   ${result_root}"
echo "Calibration modality: ${calibration_modality}"
if [[ "${calibration_modality}" == "text" ]]; then
  echo "Text calibration data:  ${text_calibration_data}"
  echo "Text calibration split: ${text_calibration_split}"
fi
echo "Sparsity:  ${sparsity_ratio}"
if [[ "${method}" == "tamp" ]]; then
  echo "TAMP max sparsity per layer: ${effective_max_sparsity}"
  if [[ "${calibration_modality}" == "text" ]]; then
    echo "TAMP text definition: Text-AMIA; Text-DAS s=s_l; importance=3*(1-s_l)"
  fi
fi
echo "Eval list: ${evals}"

if [[ "${calibration_modality}" == "text" ]]; then
  preflight_cmd=(
    "${python_bin}" "${text_preflight}"
    --model-path "${base_model_path}"
    --data-path "${text_calibration_data}"
    --task-split-path "${text_calibration_split}"
    --sources mathvista mmbench mmmu okvqa
    --nsamples "${nsamples}"
  )
  if [[ "${method}" == "tamp" ]]; then
    preflight_cmd+=(--min-token-count 2)
  fi
  echo "[${method}/text] calibration preflight command: ${preflight_cmd[*]}"
  "${preflight_cmd[@]}"
fi

for source in mathvista mmbench mmmu okvqa; do
  run_name="$(run_name_for_source "${source}")"
  output_dir="${output_root}/${run_name}"
  if [[ "${run_prune}" == "1" ]]; then
    run_prune_for_source "${source}" "${output_dir}"
    validate_model_for_source "${source}" "${output_dir}"
  fi
  if [[ "${run_eval}" == "1" ]]; then
    run_eval_for_source "${source}" "${output_dir}" "${run_name}"
  fi
done

echo "Qwen2-VL ${method} four-calibration pruning and evaluation completed."
