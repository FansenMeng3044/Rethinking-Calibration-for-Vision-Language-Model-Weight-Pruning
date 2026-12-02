#!/usr/bin/env bash
export CALIBRATION_PARTITION_MANIFEST="${CALIBRATION_PARTITION_MANIFEST:-/private/workspace/hycui/mfs/calibration_partitions_20261202_v2/partitions.json}"
set -Eeuo pipefail

python_bin="${QWEN_FULL_PYTHON:-/private/workspace/hycui/envs/qwen2vl/bin/python}"
tamp_project_dir="${QWEN_FULL_TAMP_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
lmms_eval_source_dir="${QWEN_FULL_LMMS_EVAL_SOURCE_DIR:-/private/workspace/hycui/project/lmms-eval-official}"
base_model_path="${QWEN_FULL_BASE_MODEL_PATH:-/private/workspace/hycui/model/Qwen2-VL-7B-Instruct}"
image_root="${QWEN_FULL_IMAGE_ROOT:-/private/workspace/hycui/mfs}"
cuda_device="${QWEN_FULL_CUDA_DEVICE:-0}"
evals="${QWEN_FULL_EVALS:-mmbench okvqa mmmu mathvista}"
result_root="${QWEN_FULL_RESULT_ROOT:-${tamp_project_dir}/results/qwen2vl7b_full_precision_four_eval}"
run_name="${QWEN_FULL_RUN_NAME:-qwen2-vl-7b_full_precision}"
eval_min_free_mib="${QWEN_FULL_EVAL_MIN_FREE_MIB:-24000}"
eval_cache_root="${QWEN_FULL_EVAL_CACHE_DIR:-/tmp/hycui_qwen_full_lmms_eval_cache}"
dry_run="${QWEN_FULL_DRY_RUN:-0}"

mmbench_file="${QWEN_FULL_MMBENCH_FILE:-${tamp_project_dir}/MMBench_eval/en/dev-00000-of-00001.parquet}"
okvqa_file="${QWEN_FULL_OKVQA_FILE:-${image_root}/okvqa/okvqa_val2014_local.jsonl}"
mmmu_dataset_root="${QWEN_FULL_MMMU_DATASET_ROOT:-${tamp_project_dir}/MMMU_single_image}"
mathvista_file="${QWEN_FULL_MATHVISTA_FILE:-${CALIBRATION_PARTITION_MANIFEST%/*}/evaluation/mathvista_parent.parquet}"
mathvista_annotation_file="${QWEN_FULL_MATHVISTA_ANNOTATION_FILE:-${CALIBRATION_PARTITION_MANIFEST}}"
mathvista_image_dir="${QWEN_FULL_MATHVISTA_IMAGE_DIR:-${image_root}/mathvista/images}"

require_file() {
  local path="$1"
  if [[ ! -f "${path}" ]]; then
    echo "Missing required file: ${path}" >&2
    exit 2
  fi
}

require_dir() {
  local path="$1"
  if [[ ! -d "${path}" ]]; then
    echo "Missing required directory: ${path}" >&2
    exit 2
  fi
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
for index, line in enumerate(lines):
    if line.lstrip().startswith("dev:"):
        indent = line[: len(line) - len(line.lstrip())]
        lines[index] = f"{indent}dev: {dataset}"
        break
else:
    raise SystemExit("MMBench task YAML has no dev data_files entry")
destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
}

preflight_eval_for() {
  local benchmark="$1"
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
          --model-path "${base_model_path}"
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

require_file "${python_bin}"
require_dir "${lmms_eval_source_dir}/lmms_eval"
require_dir "${tamp_project_dir}/lmms_tasks"
require_file "${base_model_path}/config.json"
mkdir -p "${result_root}" "${eval_cache_root}/huggingface" "${eval_cache_root}/datasets"

echo "Qwen2-VL-7B full-precision four-eval baseline"
echo "Model:     ${base_model_path}"
echo "Results:   ${result_root}/${run_name}"
echo "GPU:       ${cuda_device}"
echo "Eval list: ${evals}"

for benchmark in ${evals}; do
  task_name="$(qwen_eval_task_for "${benchmark}")"
  include_path="$(qwen_eval_include_path_for "${benchmark}")"
  eval_output="${result_root}/${run_name}/${benchmark}"

  if has_eval_artifacts "${eval_output}"; then
    echo "[full/${benchmark}] eval already exists, skip: ${eval_output}"
    continue
  fi

  preflight_eval_for "${benchmark}"

  tmp_task_dir=""
  if [[ "${benchmark}" == "mmbench" ]]; then
    tmp_task_dir="$(mktemp -d "${TMPDIR:-/tmp}/qwen-full-mmbench-task.XXXXXX")"
    prepare_mmbench_task_dir "${tmp_task_dir}"
    include_path="${tmp_task_dir}"
  fi

  cmd=(
    "${python_bin}" -m disjoint_eval eval
    --model qwen2_vl
    --model_args "pretrained=${base_model_path}"
    --tasks "${task_name}"
    --include_path "${include_path}"
    --batch_size 1
    --log_samples
    --log_samples_suffix "${run_name}"
    --output_path "${eval_output}"
  )
  if [[ -n "${QWEN_FULL_EVAL_LIMIT:-}" ]]; then
    cmd+=(--limit "${QWEN_FULL_EVAL_LIMIT}")
  fi

  echo "[full/${benchmark}] eval command: CUDA_VISIBLE_DEVICES=${cuda_device} PYTHONPATH=${lmms_eval_source_dir}:${tamp_project_dir} ${cmd[*]}"
  if [[ "${dry_run}" == "1" ]]; then
    [[ -z "${tmp_task_dir}" ]] || rm -rf -- "${tmp_task_dir}"
    continue
  fi

  check_eval_gpu_memory "${cuda_device}"
  mkdir -p "${eval_output}"
  (
    cd "${tamp_project_dir}"
    export CUDA_VISIBLE_DEVICES="${cuda_device}"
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

echo "Qwen2-VL-7B full-precision four-eval baseline completed."
