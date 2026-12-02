#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Run the explicit text-only, zero-visual-token ATV ablation on LLaVA-NeXT 8B.

Usage:
  bash scripts/prune/atv_textonly_fourcalib_llava_next_8b_prune.sh \
    [all|mathvista|mmbench|mmmu|okvqa] [SPARSITY]

Defaults:
  source=all, SPARSITY=0.5, 128 pure-text samples per source.

This is not official multimodal ATV. It is the controlled degeneration where:
  - the vision tower is bypassed;
  - visual token count and selected visual-token count k are both zero;
  - every valid non-padding language token contributes activation statistics;
  - uniform sparsity is applied only to the LLaVA language backbone.

Environment overrides:
  ATV_TEXT_PROJECT_DIR   checkout (default /private/workspace/hycui/project/Tamp)
  ATV_TEXT_PYTHON        conda Python
  ATV_TEXT_MODEL_PATH    dense LLaVA-NeXT 8B model
  ATV_TEXT_DATA_PATH     combined pure-text JSON
  ATV_TEXT_TASK_SPLIT    combined task split JSON
  ATV_TEXT_RESULTS_DIR   pruned-model parent directory
  ATV_TEXT_LOG_DIR       log directory
  ATV_TEXT_CUDA_DEVICE   physical GPU index (default 0)
  ATV_TEXT_NSAMPLES      samples per source (default 128)
  ATV_TEXT_SEED          sampling seed (default 42)
  ATV_TEXT_DRY_RUN       1 validates and prints without pruning
  ATV_TEXT_OVERWRITE     1 permits an existing output directory
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

source_arg="${1:-all}"
sparsity_ratio="${2:-${ATV_TEXT_SPARSITY:-0.5}}"
project_dir="${ATV_TEXT_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
python_bin="${ATV_TEXT_PYTHON:-/private/workspace/hycui/envs/tamp/bin/python}"
model_path="${ATV_TEXT_MODEL_PATH:-/private/workspace/hycui/model/llama3-llava-next-8b}"
data_path="${ATV_TEXT_DATA_PATH:-/private/workspace/hycui/mfs/calibration_answers_v1/four_calibration_qa_seed42.json}"
task_split_path="${ATV_TEXT_TASK_SPLIT:-/private/workspace/hycui/mfs/calibration_answers_v1/four_calibration_qa_seed42_task_split.json}"
results_dir="${ATV_TEXT_RESULTS_DIR:-/private/workspace/hycui/model/atv_textonly_pruned_answers_v1}"
log_dir="${ATV_TEXT_LOG_DIR:-/private/workspace/hycui/mfs/atv_textonly_logs_answers_v1}"
cuda_device="${ATV_TEXT_CUDA_DEVICE:-0}"
nsamples="${ATV_TEXT_NSAMPLES:-128}"
seed="${ATV_TEXT_SEED:-42}"
min_free_mib="${ATV_TEXT_MIN_FREE_MIB:-42000}"
dry_run="${ATV_TEXT_DRY_RUN:-0}"
overwrite="${ATV_TEXT_OVERWRITE:-0}"

case "${source_arg}" in
  all)
    read -r -a sources <<< \
      "${ATV_TEXT_SOURCES:-mathvista mmbench mmmu okvqa}"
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
  echo "SPARSITY must be finite and strictly between 0 and 1." >&2
  exit 2
fi
if ! [[ "${nsamples}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ATV_TEXT_NSAMPLES must be a positive integer." >&2
  exit 2
fi
for flag in "${dry_run}" "${overwrite}"; do
  if [[ "${flag}" != "0" && "${flag}" != "1" ]]; then
    echo "ATV_TEXT_DRY_RUN/OVERWRITE must be 0 or 1." >&2
    exit 2
  fi
done

evaluate_py="${project_dir}/llava/evaluate.py"
pruner_py="${project_dir}/llava/pruners/wanda_pruner.py"
preflight="${project_dir}/scripts/prune/check_tamp_text_llava_next_8b.py"
for path in "${evaluate_py}" "${pruner_py}" "${preflight}"; do
  [[ -f "${path}" ]] || {
    echo "Required code is missing: ${path}" >&2
    exit 2
  }
done
[[ -x "${python_bin}" ]] || {
  echo "ATV Python is not executable: ${python_bin}" >&2
  exit 2
}
grep -q "compute_atv_text_only_selection" "${pruner_py}" || {
  echo "Text-only ATV implementation is missing from ${pruner_py}" >&2
  exit 2
}

export CUDA_VISIBLE_DEVICES="${cuda_device}"
export PYTHONPATH="${project_dir}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

"${python_bin}" "${preflight}" \
  --project-dir "${project_dir}" \
  --model-path "${model_path}" \
  --data-path "${data_path}" \
  --task-split-path "${task_split_path}" \
  --sources "${sources[@]}" \
  --nsamples "${nsamples}"

if [[ "${dry_run}" != "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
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

for source in "${sources[@]}"; do
  run_name="${model_name}_atv_textonly_${source}_s${safe_sparsity}_seed${seed}"
  output_dir="${results_dir}/${run_name}"
  log_file="${log_dir}/${run_name}.log"
  command=(
    "${python_bin}" "${evaluate_py}"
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
    --prune_method atv
    --token_selection atv
    --alpha 1
    --sparsity_ratio_granularity none
    --save_model "${output_dir}"
  )

  echo
  echo "Source:       ${source} (${nsamples} text-only samples)"
  echo "Mode:         ATV text_only_zero_visual (k=0, padding masked)"
  echo "Sparsity:     ${sparsity_ratio} uniform, language backbone only"
  echo "Output:       ${output_dir}"
  echo "Log:          ${log_file}"
  printf 'Command:      '
  printf '%q ' "${command[@]}"
  printf '\n'

  if [[ "${dry_run}" == "1" ]]; then
    continue
  fi
  if [[ -e "${output_dir}" && "${overwrite}" != "1" ]]; then
    echo "Output already exists: ${output_dir}" >&2
    echo "Set ATV_TEXT_OVERWRITE=1 only if overwriting is intentional." >&2
    exit 2
  fi

  mkdir -p "${results_dir}" "${log_dir}"
  cd "${project_dir}"
  "${command[@]}" 2>&1 | tee "${log_file}"

  if [[ ! -f "${output_dir}/config.json" ||
        ! -f "${output_dir}/atv_metadata.json" ]]; then
    echo "Text-only ATV output is incomplete: ${output_dir}" >&2
    exit 2
  fi
  echo "[${source}] completed: ${output_dir}"
done

if [[ "${dry_run}" == "1" ]]; then
  echo "Text-only ATV dry-run complete; pruning was not started."
else
  echo "All requested text-only ATV pruning runs completed."
fi
