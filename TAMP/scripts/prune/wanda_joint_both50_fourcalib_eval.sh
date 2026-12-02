#!/usr/bin/env bash
export CALIBRATION_PARTITION_MANIFEST="${CALIBRATION_PARTITION_MANIFEST:-/private/workspace/hycui/mfs/calibration_partitions_20261202_v2/partitions.json}"
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Pure Wanda: prune both the ViT and LLM to 50% with four multimodal
calibration sources, then evaluate every checkpoint on four benchmarks.

Usage:
  bash scripts/prune/wanda_joint_both50_fourcalib_eval.sh \
    [all|mathvista|mmbench|mmmu|okvqa]

The full run creates four checkpoints and 16 evaluations. Important
overrides:
  WANDA_MATRIX_CUDA_DEVICE       physical GPU (default: 1)
  WANDA_MATRIX_NSAMPLES          calibration samples (default: 128)
  WANDA_MATRIX_SOURCES           sources used when the argument is all
  WANDA_MATRIX_EVALS             evaluations per checkpoint
  WANDA_MATRIX_EVAL_LIMIT        lmms-eval smoke-test limit
  WANDA_MATRIX_RUN_PRUNE         1/0
  WANDA_MATRIX_RUN_EVAL          1/0
  WANDA_MATRIX_DRY_RUN           1 validates and prints commands
  WANDA_MATRIX_SKIP_COMPLETED    1 skips verified completed work
  WANDA_MATRIX_RECOVER_INCOMPLETE
                                 1 archives incomplete output and retries
  WANDA_MATRIX_RESULTS_DIR / WANDA_MATRIX_LOG_DIR /
  WANDA_MATRIX_EVAL_ROOT / WANDA_MATRIX_STATUS_DIR
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

source_arg="${1:-all}"
algorithm="${WANDA_MATRIX_ALGORITHM:-wanda}"
case "${algorithm}" in
  wanda)
    algorithm_label="Pure Wanda"
    algorithm_slug="wanda"
    prune_method="wanda"
    ;;
  sparsegpt)
    algorithm_label="Pure SparseGPT"
    algorithm_slug="sparsegpt"
    prune_method="sparsegpt"
    ;;
  *)
    echo "WANDA_MATRIX_ALGORITHM must be wanda or sparsegpt." >&2
    exit 2
    ;;
esac
project_dir="${WANDA_MATRIX_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
python_bin="${WANDA_MATRIX_PYTHON:-/private/workspace/hycui/envs/tamp/bin/python}"
model_path="${WANDA_MATRIX_MODEL_PATH:-/private/workspace/hycui/model/llama3-llava-next-8b}"
calib_dir="${WANDA_MATRIX_CALIB_DIR:-/private/workspace/hycui/mfs/calibration_sharegpt4v}"
image_root="${WANDA_MATRIX_IMAGE_ROOT:-/private/workspace/hycui/mfs}"
cuda_device="${WANDA_MATRIX_CUDA_DEVICE:-1}"
nsamples="${WANDA_MATRIX_NSAMPLES:-128}"
seed="${WANDA_MATRIX_SEED:-42}"
run_prune="${WANDA_MATRIX_RUN_PRUNE:-1}"
run_eval="${WANDA_MATRIX_RUN_EVAL:-1}"
dry_run="${WANDA_MATRIX_DRY_RUN:-0}"
skip_completed="${WANDA_MATRIX_SKIP_COMPLETED:-1}"
recover_incomplete="${WANDA_MATRIX_RECOVER_INCOMPLETE:-1}"
eval_limit="${WANDA_MATRIX_EVAL_LIMIT:-}"
evals="${WANDA_MATRIX_EVALS:-mmbench okvqa mmmu mathvista}"
prune_min_free_mib="${WANDA_MATRIX_PRUNE_MIN_FREE_MIB:-38000}"
results_dir="${WANDA_MATRIX_RESULTS_DIR:-/private/workspace/hycui/model/${algorithm_slug}_joint_both50_pruned}"
log_dir="${WANDA_MATRIX_LOG_DIR:-/private/workspace/hycui/mfs/${algorithm_slug}_joint_both50_logs}"
eval_root="${WANDA_MATRIX_EVAL_ROOT:-${project_dir}/results/${algorithm_slug}_joint_both50_fourcalib}"
status_dir="${WANDA_MATRIX_STATUS_DIR:-${project_dir}/results/${algorithm_slug}_joint_both50_controller}"

case "${source_arg}" in
  all)
    read -r -a sources <<< \
      "${WANDA_MATRIX_SOURCES:-mathvista mmbench mmmu okvqa}"
    ;;
  mathvista|mmbench|mmmu|okvqa)
    sources=("${source_arg}")
    ;;
  *)
    echo "Unsupported calibration source: ${source_arg}" >&2
    usage >&2
    exit 2
    ;;
esac

if ! [[ "${nsamples}" =~ ^[1-9][0-9]*$ ]]; then
  echo "WANDA_MATRIX_NSAMPLES must be a positive integer." >&2
  exit 2
fi
if ! [[ "${prune_min_free_mib}" =~ ^[0-9]+$ ]]; then
  echo "WANDA_MATRIX_PRUNE_MIN_FREE_MIB must be non-negative." >&2
  exit 2
fi
for flag in \
  "${run_prune}" "${run_eval}" "${dry_run}" "${skip_completed}" \
  "${recover_incomplete}"; do
  if [[ "${flag}" != "0" && "${flag}" != "1" ]]; then
    echo "RUN/DRY_RUN/SKIP/RECOVER flags must be 0 or 1." >&2
    exit 2
  fi
done
if [[ "${run_prune}" == "0" && "${run_eval}" == "0" ]]; then
  echo "At least one of RUN_PRUNE/RUN_EVAL must be 1." >&2
  exit 2
fi
for source in "${sources[@]}"; do
  case "${source}" in
    mathvista|mmbench|mmmu|okvqa) ;;
    *)
      echo "Unsupported source in WANDA_MATRIX_SOURCES: ${source}" >&2
      exit 2
      ;;
  esac
done
for benchmark in ${evals}; do
  case "${benchmark}" in
    mmbench|okvqa|mmmu|mathvista) ;;
    *)
      echo "Unsupported benchmark in WANDA_MATRIX_EVALS: ${benchmark}" >&2
      exit 2
      ;;
  esac
done

evaluate_py="${project_dir}/llava/evaluate.py"
model_checker="${project_dir}/scripts/prune/check_${algorithm_slug}_joint_pruned_model.py"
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
  echo "Dense model is missing: ${model_path}" >&2
  exit 2
}
[[ -d "${calib_dir}" && -d "${image_root}" ]] || {
  echo "Calibration directory or image root is missing." >&2
  exit 2
}

mkdir -p "${status_dir}"
current_phase="preflight"
current_source=""
current_benchmark=""
completed_models=0
completed_evals=0
total_models="${#sources[@]}"
total_evals="$((total_models * $(wc -w <<< "${evals}")))"

write_state() {
  local phase="$1"
  local message="$2"
  local temporary="${status_dir}/state.json.tmp.$$"
  printf '{\n' > "${temporary}"
  printf '  "updated_at": "%s",\n' "$(date --iso-8601=seconds)" >> "${temporary}"
  printf '  "phase": "%s",\n' "${phase}" >> "${temporary}"
  printf '  "source": "%s",\n' "${current_source}" >> "${temporary}"
  printf '  "benchmark": "%s",\n' "${current_benchmark}" >> "${temporary}"
  printf '  "completed_models": %d,\n' "${completed_models}" >> "${temporary}"
  printf '  "total_models": %d,\n' "${total_models}" >> "${temporary}"
  printf '  "completed_evals": %d,\n' "${completed_evals}" >> "${temporary}"
  printf '  "total_evals": %d,\n' "${total_evals}" >> "${temporary}"
  printf '  "message": "%s"\n' "${message}" >> "${temporary}"
  printf '}\n' >> "${temporary}"
  mv -- "${temporary}" "${status_dir}/state.json"
}

on_error() {
  local rc=$?
  set +e
  write_state "failed" "pipeline exited with code ${rc}"
  echo "Pipeline failed in ${current_phase} (${current_source}/${current_benchmark}), rc=${rc}" >&2
  exit "${rc}"
}
trap on_error ERR

print_command() {
  printf '  '
  printf '%q ' "$@"
  printf '\n'
}

archive_incomplete() {
  local path="$1"
  [[ -e "${path}" ]] || return 0
  local archived="${path}.incomplete_$(date +%Y%m%d_%H%M%S)_$$"
  mv -- "${path}" "${archived}"
  echo "Archived incomplete output: ${archived}"
}

validate_source() {
  local source="$1"
  local data_path="${calib_dir}/${source}_calibration_sharegpt4v.json"
  local split_path="${calib_dir}/${source}_task_split.json"
  "${python_bin}" - \
    "${data_path}" "${split_path}" "${source}" \
    "${image_root}" "${nsamples}" <<'PY'
import json
import os
import sys

data_path, split_path, source, image_root, samples_text = sys.argv[1:]
samples = int(samples_text)
with open(data_path, "r", encoding="utf-8") as handle:
    rows = json.load(handle)
with open(split_path, "r", encoding="utf-8") as handle:
    splits = json.load(handle)
if not isinstance(rows, list):
    raise SystemExit(f"{data_path}: top level is not a list")
bounds = splits.get(source)
if not (
    isinstance(bounds, list)
    and len(bounds) == 2
    and all(isinstance(value, int) for value in bounds)
):
    raise SystemExit(f"{split_path}: invalid range for {source}")
start, end = bounds
if not 0 <= start < end <= len(rows) or end - start < samples:
    raise SystemExit(
        f"{source}: invalid/short range [{start}, {end}), samples={samples}"
    )
errors = []
for index in range(start, end):
    row = rows[index]
    image = row.get("image") if isinstance(row, dict) else None
    image_path = (
        image
        if isinstance(image, str) and os.path.isabs(image)
        else os.path.join(image_root, image or "")
    )
    turns = row.get("conversations") if isinstance(row, dict) else None
    if not image or not os.path.isfile(image_path):
        errors.append(f"row {index}: missing image {image_path}")
    if not isinstance(turns, list) or len(turns) != 2:
        errors.append(f"row {index}: expected two conversation turns")
if errors:
    raise SystemExit("\n".join(errors[:10]))
print(
    f"Calibration READY: source={source}, available={end-start}, "
    f"samples={samples}"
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
          { echo "MathVista parquet is missing." >&2; return 2; }
        [[ -s "${CALIBRATION_PARTITION_MANIFEST}" ]] ||
          { echo "MathVista annotations are missing." >&2; return 2; }
        [[ -d "${TAMP_MATHVISTA_IMAGE_DIR:-/private/workspace/hycui/mfs/mathvista/images}" ]] ||
          { echo "MathVista images are missing." >&2; return 2; }
        ;;
    esac
  done
  echo "All requested local evaluation assets: READY"
}

require_prune_memory() {
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  local free_mib
  free_mib="$(
    nvidia-smi --id="${cuda_device}" --query-gpu=memory.free \
      --format=csv,noheader,nounits | head -n 1 | tr -d ' '
  )"
  if [[ "${free_mib}" =~ ^[0-9]+$ ]] &&
     ((free_mib < prune_min_free_mib)); then
    echo "GPU ${cuda_device} has ${free_mib} MiB free; need ${prune_min_free_mib} MiB." >&2
    return 3
  fi
}

model_name="$(basename "${model_path%/}")"
run_name_for_source() {
  printf '%s_%s_joint_%s_llm0p5_vit0p5_seed%s' \
    "${model_name}" "${algorithm_slug}" "$1" "${seed}"
}

model_is_complete() {
  "${python_bin}" "${model_checker}" \
    --base-model "${model_path}" \
    --pruned-model "$2" \
    --target-sparsity 0.5 \
    --expected-task "$1" \
    --expected-samples "${nsamples}" >/dev/null 2>&1
}

verify_saved_model() {
  "${python_bin}" "${model_checker}" \
    --base-model "${model_path}" \
    --pruned-model "$2" \
    --target-sparsity 0.5 \
    --expected-task "$1" \
    --expected-samples "${nsamples}"
}

eval_command_for() {
  local benchmark="$1"
  local checkpoint="$2"
  local output="$3"
  case "${benchmark}" in
    mmbench) command=(bash "${eval_mmbench}" "${checkpoint}" llava "${output}") ;;
    okvqa) command=(bash "${eval_okvqa}" "${checkpoint}" llava "${output}") ;;
    mmmu) command=(bash "${eval_mmmu}" "${checkpoint}" llava "${output}") ;;
    mathvista) command=(bash "${eval_mathvista}" "${checkpoint}" llava "${output}") ;;
  esac
}

eval_is_complete() {
  local output="$1"
  [[ -d "${output}" ]] || return 1
  local result_count sample_count
  result_count="$(find "${output}" -type f -name '*results*.json' | wc -l)"
  sample_count="$(find "${output}" -type f -name '*samples*.jsonl' | wc -l)"
  ((result_count >= 1 && sample_count >= 1))
}

export TAMP_PROJECT_DIR="${project_dir}"
export TAMP_PYTHON="${python_bin}"
export TAMP_EVAL_CUDA_DEVICE="${cuda_device}"
export TAMP_EVAL_LIMIT="${eval_limit}"
export TAMP_EVAL_MIN_FREE_MIB="${WANDA_MATRIX_EVAL_MIN_FREE_MIB:-24000}"
export CUDA_VISIBLE_DEVICES="${cuda_device}"
export PYTHONPATH="${project_dir}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

write_state "preflight" "validating calibration and evaluation assets"
for source in "${sources[@]}"; do
  validate_source "${source}"
done
if [[ "${run_eval}" == "1" ]]; then
  preflight_eval_assets
fi

echo "Algorithm:             ${algorithm_label} (no AMIA, DAS, or ATV)"
echo "Calibration sources:   ${sources[*]}"
echo "Benchmarks per model:  ${evals}"
echo "Expected models/evals: ${total_models}/${total_evals}"
echo "Physical GPU:          ${cuda_device}"
echo "Sparsity:              LLM=0.5, ViT=0.5, unstructured"
[[ -z "${eval_limit}" ]] || echo "Evaluation limit:      ${eval_limit}"

for source in "${sources[@]}"; do
  current_source="${source}"
  current_benchmark=""
  run_name="$(run_name_for_source "${source}")"
  output_dir="${results_dir}/${run_name}"
  log_file="${log_dir}/${run_name}.log"
  data_path="${calib_dir}/${source}_calibration_sharegpt4v.json"
  task_split_path="${calib_dir}/${source}_task_split.json"
  prune_command=(
    "${python_bin}" "${evaluate_py}"
    --model_path "${model_path}"
    --conv_mode llava_llama_3
    --data_path "${data_path}"
    --task_split_path "${task_split_path}"
    --task_name "${source}"
    --image_folder "${image_root}"
    --calibration_modality multimodal
    --seed "${seed}"
    --nsamples "${nsamples}"
    --sample_select random
    --llm_sparsity_ratio 0.5
    --vit_sparsity_ratio 0.5
    --sparsity_type unstructured
    --sparsity_ratio_granularity none
    --prune_method "${prune_method}"
    --token_selection naive
    --save_model "${output_dir}"
  )

  echo
  echo "===== ${algorithm_label} calibration: ${source} ====="
  echo "Saved model: ${output_dir}"
  echo "Prune log:   ${log_file}"
  print_command "${prune_command[@]}"

  if [[ "${dry_run}" != "1" ]]; then
    current_phase="prune"
    write_state "pruning" "running or validating ${algorithm_slug} checkpoint"
    if [[ "${run_prune}" == "1" ]]; then
      if model_is_complete "${source}" "${output_dir}" &&
         [[ "${skip_completed}" == "1" ]]; then
        echo "Verified checkpoint exists; skipping prune."
      else
        if [[ -e "${output_dir}" ]]; then
          if [[ "${recover_incomplete}" == "1" ]]; then
            archive_incomplete "${output_dir}"
          else
            echo "Incomplete checkpoint exists: ${output_dir}" >&2
            exit 2
          fi
        fi
        require_prune_memory
        mkdir -p "${results_dir}" "${log_dir}"
        cd "${project_dir}"
        "${prune_command[@]}" 2>&1 | tee "${log_file}"
      fi
    else
      echo "Prune disabled; validating existing checkpoint."
    fi
    verify_saved_model "${source}" "${output_dir}"
    completed_models=$((completed_models + 1))
    write_state "checkpoint_ready" "checkpoint verified"
  fi

  [[ "${run_eval}" == "1" ]] || continue
  for benchmark in ${evals}; do
    current_phase="eval"
    current_benchmark="${benchmark}"
    benchmark_output="${eval_root}/${run_name}/${benchmark}"
    eval_command_for "${benchmark}" "${output_dir}" "${benchmark_output}"
    echo
    echo "Eval ${source} -> ${benchmark}"
    echo "Output: ${benchmark_output}"
    print_command "${command[@]}"

    if [[ "${dry_run}" == "1" ]]; then
      continue
    fi
    write_state "evaluating" "running or validating benchmark"
    if eval_is_complete "${benchmark_output}" &&
       [[ "${skip_completed}" == "1" ]]; then
      echo "Complete evaluation exists; skipping."
    else
      if [[ -e "${benchmark_output}" ]]; then
        if [[ "${recover_incomplete}" == "1" ]]; then
          archive_incomplete "${benchmark_output}"
        else
          echo "Incomplete evaluation exists: ${benchmark_output}" >&2
          exit 2
        fi
      fi
      mkdir -p "${benchmark_output}"
      "${command[@]}" 2>&1 | tee "${benchmark_output}/run.log"
      if ! eval_is_complete "${benchmark_output}"; then
        echo "Evaluation output is incomplete: ${benchmark_output}" >&2
        exit 2
      fi
    fi
    completed_evals=$((completed_evals + 1))
    write_state "evaluation_ready" "benchmark verified"
  done
done

current_phase="complete"
current_source=""
current_benchmark=""
if [[ "${dry_run}" == "1" ]]; then
  write_state "dry_run_complete" "validation and command rendering complete"
  echo
  echo "${algorithm_label} ViT+LLM 4x4 dry run completed."
else
  write_state "complete" "all requested checkpoints and evaluations verified"
  echo
  echo "${algorithm_label} ViT+LLM four-calibration/four-evaluation run completed."
fi
