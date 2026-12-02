#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Run the single-modality reduction of TAMP on LLaVA-NeXT 8B, then evaluate.

Usage:
  bash scripts/prune/tamp_text_fourcalib_llava_next_8b_prune_eval.sh \
    [all|mathvista|mmbench|mmmu|okvqa] [SPARSITY]

Defaults:
  source=all, SPARSITY=0.5, 128 pure-text samples per source.

Main environment overrides:
  TAMP_TEXT_PROJECT_DIR    checkout (default /private/workspace/hycui/project/Tamp)
  TAMP_TEXT_PYTHON         conda Python
  TAMP_TEXT_MODEL_PATH     dense LLaVA-NeXT 8B model
  TAMP_TEXT_DATA_PATH      combined pure-text JSON
  TAMP_TEXT_TASK_SPLIT     combined task split JSON
  TAMP_TEXT_RESULTS_DIR    pruned-model parent directory
  TAMP_TEXT_EVALS          "mmbench okvqa mmmu mathvista" by default
  TAMP_TEXT_RUN_PRUNE      1 by default; set 0 for eval-only
  TAMP_TEXT_RUN_EVAL       1 by default
  TAMP_TEXT_DRY_RUN        1 validates and prints without pruning/eval
  TAMP_TEXT_OVERWRITE      1 permits save_pretrained into an existing output
  TAMP_TEXT_MAX_SPARSITY_PER_LAYER
                           optional DAS cap; default is sparsity + 0.1
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

source_arg="${1:-all}"
sparsity_ratio="${2:-${TAMP_TEXT_SPARSITY:-0.5}}"
project_dir="${TAMP_TEXT_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
python_bin="${TAMP_TEXT_PYTHON:-/private/workspace/hycui/envs/tamp/bin/python}"
model_path="${TAMP_TEXT_MODEL_PATH:-/private/workspace/hycui/model/llama3-llava-next-8b}"
data_path="${TAMP_TEXT_DATA_PATH:-/private/workspace/hycui/mfs/calibration_answers_v1/four_calibration_qa_seed42.json}"
task_split_path="${TAMP_TEXT_TASK_SPLIT:-/private/workspace/hycui/mfs/calibration_answers_v1/four_calibration_qa_seed42_task_split.json}"
results_dir="${TAMP_TEXT_RESULTS_DIR:-/private/workspace/hycui/model/tamp_text_pruned_answers_v1}"
log_dir="${TAMP_TEXT_LOG_DIR:-/private/workspace/hycui/mfs/tamp_text_logs_answers_v1}"
eval_root="${TAMP_TEXT_EVAL_ROOT:-${project_dir}/results/tamp_text_answers_v1}"
cuda_device="${TAMP_TEXT_CUDA_DEVICE:-0}"
nsamples="${TAMP_TEXT_NSAMPLES:-128}"
seed="${TAMP_TEXT_SEED:-42}"
max_sparsity="${TAMP_TEXT_MAX_SPARSITY_PER_LAYER:-}"
min_free_mib="${TAMP_TEXT_MIN_FREE_MIB:-42000}"
run_prune="${TAMP_TEXT_RUN_PRUNE:-1}"
run_eval="${TAMP_TEXT_RUN_EVAL:-1}"
dry_run="${TAMP_TEXT_DRY_RUN:-0}"
overwrite="${TAMP_TEXT_OVERWRITE:-0}"
evals="${TAMP_TEXT_EVALS:-mmbench okvqa mmmu mathvista}"

case "${source_arg}" in
  all)
    read -r -a sources <<< "${TAMP_TEXT_SOURCES:-mathvista mmbench mmmu okvqa}"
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

if ! awk -v value="${sparsity_ratio}" \
  'BEGIN { exit !(value > 0 && value < 1) }'; then
  echo "SPARSITY must be strictly between 0 and 1." >&2
  exit 2
fi
if [[ -n "${max_sparsity}" ]]; then
  if ! awk -v maximum="${max_sparsity}" -v target="${sparsity_ratio}" \
    'BEGIN { exit !(maximum >= target && maximum <= 1) }'; then
    echo "TAMP_TEXT_MAX_SPARSITY_PER_LAYER must be >= target and <= 1." >&2
    exit 2
  fi
fi
if ! [[ "${nsamples}" =~ ^[1-9][0-9]*$ ]]; then
  echo "TAMP_TEXT_NSAMPLES must be a positive integer." >&2
  exit 2
fi
for flag in "${run_prune}" "${run_eval}" "${dry_run}" "${overwrite}"; do
  if [[ "${flag}" != "0" && "${flag}" != "1" ]]; then
    echo "RUN/DRY_RUN/OVERWRITE flags must be 0 or 1." >&2
    exit 2
  fi
done

preflight="${project_dir}/scripts/prune/check_tamp_text_llava_next_8b.py"
[[ -x "${python_bin}" ]] || {
  echo "TAMP Python is not executable: ${python_bin}" >&2
  exit 2
}
[[ -f "${preflight}" ]] || {
  echo "Text-TAMP preflight is missing: ${preflight}" >&2
  exit 2
}

export PYTHONPATH="${project_dir}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES="${cuda_device}"
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TAMP_PROJECT_DIR="${project_dir}"
export TAMP_PYTHON="${python_bin}"
export TAMP_EVAL_CUDA_DEVICE="${cuda_device}"

preflight_command=(
  "${python_bin}" "${preflight}"
  --project-dir "${project_dir}"
  --model-path "${model_path}"
  --data-path "${data_path}"
  --task-split-path "${task_split_path}"
  --sources "${sources[@]}"
  --nsamples "${nsamples}"
)
if [[ "${run_eval}" == "1" ]]; then
  preflight_command+=(--require-eval)
fi
"${preflight_command[@]}"

if [[ "${run_prune}" == "1" && "${dry_run}" != "1" ]] &&
   command -v nvidia-smi >/dev/null 2>&1; then
  free_mib="$(
    nvidia-smi --id="${cuda_device}" --query-gpu=memory.free \
      --format=csv,noheader,nounits | head -n 1 | tr -d ' '
  )"
  if [[ "${free_mib}" =~ ^[0-9]+$ ]] && (( free_mib < min_free_mib )); then
    echo "GPU ${cuda_device} has ${free_mib} MiB free; need ${min_free_mib} MiB." >&2
    exit 3
  fi
fi

safe_sparsity="${sparsity_ratio//./p}"
model_name="$(basename "${model_path%/}")"
if [[ -n "${max_sparsity}" ]]; then
  effective_max_sparsity="${max_sparsity}"
else
  effective_max_sparsity="$(
    awk -v target="${sparsity_ratio}" \
      'BEGIN { value=target+0.1; if (value>1) value=1; printf "%.10g", value }'
  )"
fi

run_eval_suite() {
  local output_dir="$1"
  local run_name="$2"
  local benchmark
  for benchmark in ${evals}; do
    case "${benchmark}" in
      mmbench)
        bash "${project_dir}/scripts/eval/mmbench_en_dev_local.sh" \
          "${output_dir}" llava "${eval_root}/${run_name}/mmbench_en_dev"
        ;;
      okvqa)
        bash "${project_dir}/scripts/eval/okvqa_val2014_local.sh" \
          "${output_dir}" llava "${eval_root}/${run_name}/okvqa_val2014"
        ;;
      mmmu)
        bash "${project_dir}/scripts/eval/mmmu_val_local.sh" \
          "${output_dir}" llava "${eval_root}/${run_name}/mmmu_val"
        ;;
      mathvista)
        bash "${project_dir}/scripts/eval/mathvista_testmini_full_holdout.sh" \
          "${output_dir}" llava "${eval_root}/${run_name}/mathvista_testmini_full_holdout"
        ;;
      *)
        echo "Unsupported eval in TAMP_TEXT_EVALS: ${benchmark}" >&2
        return 2
        ;;
    esac
  done
}

for source in "${sources[@]}"; do
  run_name="${model_name}_tamp_text_${source}_s${safe_sparsity}_seed${seed}"
  output_dir="${results_dir}/${run_name}"
  log_file="${log_dir}/${run_name}.log"
  command=(
    "${python_bin}" "${project_dir}/llava/evaluate.py"
    --model_path "${model_path}"
    --conv_mode llava_llama_3
    --data_path "${data_path}"
    --task_split_path "${task_split_path}"
    --task_name "${source}"
    --calibration_modality text
    --seed "${seed}"
    --nsamples "${nsamples}"
    --sample_select random
    --llm_sparsity_ratio "${sparsity_ratio}"
    --vit_sparsity_ratio 0
    --sparsity_type unstructured
    --prune_method tamp
    --save_model "${output_dir}"
  )
  if [[ -n "${max_sparsity}" ]]; then
    command+=(--max_sparsity_per_layer "${max_sparsity}")
  fi

  echo
  echo "Source:       ${source} (${nsamples} text-only samples)"
  echo "Definition:   Text-AMIA; Text-DAS s=s_l"
  echo "DAS score:    3*(1-s_l); exact global keep budget"
  echo "Sparsity:     ${sparsity_ratio} (max per layer ${effective_max_sparsity})"
  echo "Output:       ${output_dir}"
  printf 'Command:      '
  printf '%q ' "${command[@]}"
  printf '\n'

  if [[ "${dry_run}" == "1" ]]; then
    continue
  fi

  if [[ "${run_prune}" == "1" ]]; then
    if [[ -e "${output_dir}" && "${overwrite}" != "1" ]]; then
      echo "Output already exists: ${output_dir}" >&2
      echo "Use TAMP_TEXT_RUN_PRUNE=0 for eval-only or explicitly set TAMP_TEXT_OVERWRITE=1." >&2
      exit 2
    fi
    mkdir -p "${results_dir}" "${log_dir}"
    cd "${project_dir}"
    "${command[@]}" 2>&1 | tee "${log_file}"
  fi

  if [[ ! -f "${output_dir}/config.json" ||
        ! -f "${output_dir}/tamp_text_metadata.json" ]]; then
    echo "Pruned Text-TAMP model is incomplete: ${output_dir}" >&2
    exit 2
  fi

  if [[ "${run_eval}" == "1" ]]; then
    run_eval_suite "${output_dir}" "${run_name}"
  fi
done

if [[ "${dry_run}" == "1" ]]; then
  echo "Text-TAMP dry-run complete; pruning and eval were not started."
else
  echo "All requested Text-TAMP runs completed."
fi
