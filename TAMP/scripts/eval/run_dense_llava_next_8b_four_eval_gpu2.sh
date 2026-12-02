#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="${TAMP_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
model_path="${DENSE_LLAVA_MODEL_PATH:-/private/workspace/hycui/model/llama3-llava-next-8b}"
gpu_id="${DENSE_LLAVA_EVAL_GPU:-2}"
output_root="${DENSE_LLAVA_EVAL_OUTPUT_ROOT:-${project_dir}/results/dense_llava_next_8b_full_precision_four_eval}"
status_dir="${output_root}/controller"
state_file="${status_dir}/state.json"
pid_file="${status_dir}/pipeline.pid"
lock_file="${status_dir}/pipeline.lock"

mkdir -p "${status_dir}"
exec 9>"${lock_file}"
if ! flock -n 9; then
  echo "Another dense LLaVA-NeXT 8B four-eval pipeline is already running."
  exit 0
fi

if [[ ! -f "${model_path}/config.json" ]]; then
  echo "Dense model config not found: ${model_path}/config.json" >&2
  exit 2
fi

declare -A eval_scripts=(
  [mmbench]="${project_dir}/scripts/eval/mmbench_en_dev_local.sh"
  [okvqa]="${project_dir}/scripts/eval/okvqa_val2014_local.sh"
  [mmmu]="${project_dir}/scripts/eval/mmmu_val_local.sh"
  [mathvista]="${project_dir}/scripts/eval/mathvista_testmini_full_holdout.sh"
)
benchmarks=(mmbench okvqa mmmu mathvista)

for benchmark in "${benchmarks[@]}"; do
  if [[ ! -f "${eval_scripts[${benchmark}]}" ]]; then
    echo "Evaluation script not found: ${eval_scripts[${benchmark}]}" >&2
    exit 2
  fi
done

json_escape() {
  local value="$1"
  value="${value//\\/\\\\}"
  value="${value//\"/\\\"}"
  value="${value//$'\n'/\\n}"
  printf '%s' "${value}"
}

write_state() {
  local phase="$1"
  local benchmark="$2"
  local message="$3"
  local temporary="${state_file}.tmp.$$"
  local timestamp
  timestamp="$(date --iso-8601=seconds)"
  printf '{\n' > "${temporary}"
  printf '  "phase": "%s",\n' "$(json_escape "${phase}")" >> "${temporary}"
  printf '  "benchmark": "%s",\n' "$(json_escape "${benchmark}")" >> "${temporary}"
  printf '  "message": "%s",\n' "$(json_escape "${message}")" >> "${temporary}"
  printf '  "gpu": %s,\n' "${gpu_id}" >> "${temporary}"
  printf '  "pid": %s,\n' "$$" >> "${temporary}"
  printf '  "updated_at": "%s"\n' "$(json_escape "${timestamp}")" >> "${temporary}"
  printf '}\n' >> "${temporary}"
  mv -f "${temporary}" "${state_file}"
}

current_benchmark=""
pipeline_complete=0

cleanup() {
  local exit_code=$?
  rm -f "${pid_file}"
  if (( pipeline_complete == 0 )); then
    write_state \
      "failed" \
      "${current_benchmark}" \
      "Pipeline exited with code ${exit_code}; restart to resume."
  fi
}
trap cleanup EXIT

printf '%s\n' "$$" > "${pid_file}"
write_state "starting" "" "Validating GPU and beginning four evaluations."

if command -v nvidia-smi >/dev/null 2>&1; then
  free_mib="$(
    nvidia-smi \
      --id="${gpu_id}" \
      --query-gpu=memory.free \
      --format=csv,noheader,nounits |
      head -n 1 |
      tr -d ' '
  )"
  if [[ ! "${free_mib}" =~ ^[0-9]+$ ]] || (( free_mib < 24000 )); then
    echo "GPU ${gpu_id} has ${free_mib:-unknown} MiB free; at least 24000 MiB is required." >&2
    exit 3
  fi
fi

export TAMP_PROJECT_DIR="${project_dir}"
export TAMP_EVAL_CUDA_DEVICE="${gpu_id}"
export TAMP_EVAL_MIN_FREE_MIB="${TAMP_EVAL_MIN_FREE_MIB:-24000}"
export TAMP_EVAL_LIMIT=""
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

for benchmark in "${benchmarks[@]}"; do
  current_benchmark="${benchmark}"
  benchmark_dir="${output_root}/${benchmark}"
  benchmark_log="${benchmark_dir}/run.log"
  done_file="${benchmark_dir}/.done"
  mkdir -p "${benchmark_dir}"

  if [[ -f "${done_file}" ]]; then
    echo "[$(date --iso-8601=seconds)] SKIP ${benchmark}: already complete."
    continue
  fi

  write_state "running" "${benchmark}" "Evaluation is running."
  {
    echo
    echo "[$(date --iso-8601=seconds)] START ${benchmark}"
    echo "Model: ${model_path}"
    echo "GPU: ${gpu_id}"
    echo "Output: ${benchmark_dir}"
  } | tee -a "${benchmark_log}"

  if bash "${eval_scripts[${benchmark}]}" \
    "${model_path}" \
    llava \
    "${benchmark_dir}" > >(tee -a "${benchmark_log}") 2>&1; then
    printf 'completed_at=%s\n' "$(date --iso-8601=seconds)" > "${done_file}"
    echo "[$(date --iso-8601=seconds)] COMPLETE ${benchmark}" |
      tee -a "${benchmark_log}"
  else
    exit_code=$?
    echo "[$(date --iso-8601=seconds)] FAILED ${benchmark}: exit ${exit_code}" |
      tee -a "${benchmark_log}" >&2
    write_state \
      "failed" \
      "${benchmark}" \
      "Evaluation failed with exit code ${exit_code}; restart to resume."
    exit "${exit_code}"
  fi
done

current_benchmark=""
pipeline_complete=1
write_state "complete" "" "All four evaluations completed successfully."
echo "[$(date --iso-8601=seconds)] All four evaluations are complete."
