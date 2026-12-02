#!/usr/bin/env bash
export CALIBRATION_PARTITION_MANIFEST="${CALIBRATION_PARTITION_MANIFEST:-/private/workspace/hycui/mfs/calibration_partitions_20261202_v2/partitions.json}"
set -Eeuo pipefail

usage() {
  local mode_label="$1"
  cat <<EOF
Run four ${mode_label} ATV calibration prunes and evaluate every saved model
on MMBench, OK-VQA, MMMU validation, and MathVista testmini.

Usage:
  bash $0 [all|mathvista|mmbench|mmmu|okvqa] [SPARSITY]

Defaults:
  source=all, SPARSITY=0.5, 128 samples per calibration source.
  This produces four pruned models and runs 16 benchmark evaluations.

Shared environment overrides:
  ATV_MATRIX_PROJECT_DIR       TAMP checkout
  ATV_MATRIX_PYTHON            TAMP conda Python
  ATV_MATRIX_MODEL_PATH        dense LLaVA-NeXT 8B checkpoint
  ATV_MATRIX_CUDA_DEVICE       physical GPU index
  ATV_MATRIX_NSAMPLES          calibration samples per source
  ATV_MATRIX_SEED              sampling seed
  ATV_MATRIX_RUN_PRUNE         1 by default; 0 for eval-only
  ATV_MATRIX_RUN_EVAL          1 by default; 0 for prune-only
  ATV_MATRIX_EVALS             benchmark list
  ATV_MATRIX_EVAL_LIMIT        optional lmms-eval smoke limit
  ATV_MATRIX_DRY_RUN           1 validates and prints without pruning/eval
  ATV_MATRIX_OVERWRITE         1 allows existing model/result directories

Mode-specific output overrides:
  ATV_JOINT_RESULTS_DIR / ATV_JOINT_LOG_DIR / ATV_JOINT_EVAL_ROOT
  ATV_SEPARATE_RESULTS_DIR / ATV_SEPARATE_LOG_DIR /
  ATV_SEPARATE_EVAL_ROOT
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
    mode_label="multimodal joint-token"
    ;;
  separate)
    mode_label="text-only zero-visual-token"
    ;;
  *)
    echo "Internal error: unsupported mode ${mode}" >&2
    exit 2
    ;;
esac

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage "${mode_label}"
  exit 0
fi

source_arg="${1:-all}"
sparsity_ratio="${2:-${ATV_MATRIX_SPARSITY:-0.5}}"
project_dir="${ATV_MATRIX_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
python_bin="${ATV_MATRIX_PYTHON:-/private/workspace/hycui/envs/tamp/bin/python}"
model_path="${ATV_MATRIX_MODEL_PATH:-/private/workspace/hycui/model/llama3-llava-next-8b}"
cuda_device="${ATV_MATRIX_CUDA_DEVICE:-0}"
nsamples="${ATV_MATRIX_NSAMPLES:-128}"
seed="${ATV_MATRIX_SEED:-42}"
run_prune="${ATV_MATRIX_RUN_PRUNE:-1}"
run_eval="${ATV_MATRIX_RUN_EVAL:-1}"
dry_run="${ATV_MATRIX_DRY_RUN:-0}"
overwrite="${ATV_MATRIX_OVERWRITE:-0}"
eval_limit="${ATV_MATRIX_EVAL_LIMIT:-}"
evals="${ATV_MATRIX_EVALS:-mmbench okvqa mmmu mathvista}"

case "${source_arg}" in
  all)
    read -r -a sources <<< \
      "${ATV_MATRIX_SOURCES:-mathvista mmbench mmmu okvqa}"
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
  echo "ATV_MATRIX_NSAMPLES must be a positive integer." >&2
  exit 2
fi
for flag in "${run_prune}" "${run_eval}" "${dry_run}" "${overwrite}"; do
  if [[ "${flag}" != "0" && "${flag}" != "1" ]]; then
    echo "RUN/DRY_RUN/OVERWRITE flags must be 0 or 1." >&2
    exit 2
  fi
done
if [[ "${run_prune}" == "0" && "${run_eval}" == "0" ]]; then
  echo "At least one of ATV_MATRIX_RUN_PRUNE/RUN_EVAL must be 1." >&2
  exit 2
fi

case "${mode}" in
  joint)
    prune_runner="${project_dir}/scripts/prune/atv_llava_next_8b.sh"
    results_dir="${ATV_JOINT_RESULTS_DIR:-/private/workspace/hycui/model/atv_pruned_answers_v1}"
    log_dir="${ATV_JOINT_LOG_DIR:-/private/workspace/hycui/mfs/atv_logs_answers_v1}"
    eval_root="${ATV_JOINT_EVAL_ROOT:-${project_dir}/results/atv_joint_fourcalib_answers_v1}"
    alpha="${ATV_JOINT_ALPHA:-1.0}"
    calib_dir="${ATV_JOINT_CALIB_DIR:-/private/workspace/hycui/mfs/calibration_sharegpt4v}"
    image_root="${ATV_JOINT_IMAGE_ROOT:-/private/workspace/hycui/mfs}"
    ;;
  separate)
    prune_runner="${project_dir}/scripts/prune/atv_textonly_fourcalib_llava_next_8b_prune.sh"
    results_dir="${ATV_SEPARATE_RESULTS_DIR:-/private/workspace/hycui/model/atv_textonly_pruned_answers_v1}"
    log_dir="${ATV_SEPARATE_LOG_DIR:-/private/workspace/hycui/mfs/atv_textonly_logs_answers_v1}"
    eval_root="${ATV_SEPARATE_EVAL_ROOT:-${project_dir}/results/atv_separate_fourcalib_answers_v1}"
    text_data="${ATV_SEPARATE_DATA_PATH:-/private/workspace/hycui/mfs/calibration_answers_v1/four_calibration_qa_seed42.json}"
    text_split="${ATV_SEPARATE_TASK_SPLIT:-/private/workspace/hycui/mfs/calibration_answers_v1/four_calibration_qa_seed42_task_split.json}"
    ;;
esac

checker="${project_dir}/scripts/prune/check_atv_pruned_model.py"
eval_mmbench="${project_dir}/scripts/eval/mmbench_en_dev_local.sh"
eval_okvqa="${project_dir}/scripts/eval/okvqa_val2014_local.sh"
eval_mmmu="${project_dir}/scripts/eval/mmmu_val_local.sh"
eval_mathvista="${project_dir}/scripts/eval/mathvista_testmini_full_holdout.sh"

for path in \
  "${python_bin}" \
  "${prune_runner}" \
  "${checker}" \
  "${eval_mmbench}" \
  "${eval_okvqa}" \
  "${eval_mmmu}" \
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
      echo "Unsupported benchmark in ATV_MATRIX_EVALS: ${benchmark}" >&2
      exit 2
      ;;
  esac
done

export TAMP_PROJECT_DIR="${project_dir}"
export TAMP_PYTHON="${python_bin}"
export TAMP_EVAL_CUDA_DEVICE="${cuda_device}"
export TAMP_EVAL_LIMIT="${eval_limit}"
export TAMP_EVAL_MIN_FREE_MIB="${ATV_MATRIX_EVAL_MIN_FREE_MIB:-24000}"
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

safe_sparsity="${sparsity_ratio//./p}"
model_name="$(basename "${model_path%/}")"

run_name_for_source() {
  local source="$1"
  if [[ "${mode}" == "joint" ]]; then
    local safe_alpha="${alpha//./p}"
    printf '%s_atv_%s_a%s_s%s_unstructured_seed%s' \
      "${model_name}" "${source}" "${safe_alpha}" \
      "${safe_sparsity}" "${seed}"
  else
    printf '%s_atv_textonly_%s_s%s_seed%s' \
      "${model_name}" "${source}" "${safe_sparsity}" "${seed}"
  fi
}

print_command() {
  printf '  '
  printf '%q ' "$@"
  printf '\n'
}

invoke_prune() {
  local source="$1"
  if [[ "${mode}" == "joint" ]]; then
    ATV_PROJECT_DIR="${project_dir}" \
    ATV_PYTHON="${python_bin}" \
    ATV_MODEL_PATH="${model_path}" \
    ATV_CALIB_DIR="${calib_dir}" \
    ATV_IMAGE_ROOT="${image_root}" \
    ATV_RESULTS_DIR="${results_dir}" \
    ATV_LOG_DIR="${log_dir}" \
    ATV_CUDA_DEVICE="${cuda_device}" \
    ATV_NSAMPLES="${nsamples}" \
    ATV_SEED="${seed}" \
    ATV_DRY_RUN="${dry_run}" \
    ATV_OVERWRITE="${overwrite}" \
      bash "${prune_runner}" \
        "${source}" "${sparsity_ratio}" "${alpha}" unstructured
  else
    ATV_TEXT_PROJECT_DIR="${project_dir}" \
    ATV_TEXT_PYTHON="${python_bin}" \
    ATV_TEXT_MODEL_PATH="${model_path}" \
    ATV_TEXT_DATA_PATH="${text_data}" \
    ATV_TEXT_TASK_SPLIT="${text_split}" \
    ATV_TEXT_RESULTS_DIR="${results_dir}" \
    ATV_TEXT_LOG_DIR="${log_dir}" \
    ATV_TEXT_CUDA_DEVICE="${cuda_device}" \
    ATV_TEXT_NSAMPLES="${nsamples}" \
    ATV_TEXT_SEED="${seed}" \
    ATV_TEXT_DRY_RUN="${dry_run}" \
    ATV_TEXT_OVERWRITE="${overwrite}" \
      bash "${prune_runner}" "${source}" "${sparsity_ratio}"
  fi
}

verify_saved_model() {
  local source="$1"
  local output_dir="$2"
  "${python_bin}" "${checker}" \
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

verify_eval_output() {
  local output_dir="$1"
  PYTHONPATH="${project_dir}${PYTHONPATH:+:${PYTHONPATH}}" "${python_bin}" -m disjoint_eval verify --output "${output_dir}" >/dev/null 2>&1 || return 1
  local results_count
  local samples_count
  results_count="$(
    find "${output_dir}" -type f -name '*results*.json' | wc -l
  )"
  samples_count="$(
    find "${output_dir}" -type f -name '*samples*.jsonl' | wc -l
  )"
  if (( results_count < 1 || samples_count < 1 )); then
    echo "Evaluation output is incomplete: ${output_dir}" >&2
    echo "results JSON files=${results_count}, samples JSONL files=${samples_count}" >&2
    return 2
  fi
}

echo "ATV mode:              ${mode} (${mode_label})"
echo "Calibration sources:   ${sources[*]}"
echo "Benchmarks per model:  ${evals}"
echo "Expected model count:  ${#sources[@]}"
echo "Expected eval count:   $((${#sources[@]} * $(wc -w <<< "${evals}")))"
echo "GPU:                   ${cuda_device}"
echo "Sparsity:              ${sparsity_ratio} uniform, LLM only"
if [[ -n "${eval_limit}" ]]; then
  echo "Evaluation limit:       ${eval_limit}"
fi

for source in "${sources[@]}"; do
  run_name="$(run_name_for_source "${source}")"
  output_dir="${results_dir}/${run_name}"

  echo
  echo "===== ${mode} ATV calibration: ${source} ====="
  echo "Saved model: ${output_dir}"

  if [[ "${run_prune}" == "1" ]]; then
    invoke_prune "${source}"
  elif [[ "${dry_run}" != "1" ]]; then
    echo "Prune skipped; using existing model."
  fi

  if [[ "${dry_run}" != "1" ]]; then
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
    if [[ -d "${benchmark_output}" ]] &&
       find "${benchmark_output}" -mindepth 1 -print -quit | grep -q . &&
       [[ "${overwrite}" != "1" ]]; then
      echo "Evaluation output already exists: ${benchmark_output}" >&2
      echo "Set ATV_MATRIX_OVERWRITE=1 only if reuse is intentional." >&2
      exit 2
    fi
    mkdir -p "${benchmark_output}"
    "${command[@]}"
    verify_eval_output "${benchmark_output}"
  done
done

if [[ "${dry_run}" == "1" ]]; then
  echo
  echo "ATV ${mode} matrix dry-run complete; pruning/eval were not started."
else
  echo
  echo "ATV ${mode} four-calibration pruning and evaluation completed."
fi
