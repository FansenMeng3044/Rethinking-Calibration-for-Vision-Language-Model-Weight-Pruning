#!/usr/bin/env bash
set -u

runtime="${ATV_EXPERIMENT_RUNTIME:-/private/workspace/hycui/mfs/qwen_atv_official_sharegpt4v_experiment}"
baseline_model="/private/workspace/hycui/model/qwen2vl7b_atv_official_sharegpt4v_s0p6_seed21"
frozen_model="/private/workspace/hycui/model/qwen2vl7b_atv_official_sharegpt4v_sameimage_frozen_mmw0p5_s0p6_seed21"
baseline_results="/private/workspace/hycui/project/ATV-Pruning/results/qwen2vl7b_atv_official_sharegpt4v_s0p6_seed21"
frozen_results="/private/workspace/hycui/project/ATV-Pruning/results/qwen2vl7b_atv_official_sharegpt4v_sameimage_frozen_mmw0p5_s0p6_seed21"

echo "time=$(date -Is)"
for route in baseline frozen; do
  echo "===== ${route} ====="
  [[ -f "${runtime}/${route}.status" ]] &&
    cat "${runtime}/${route}.status"
  if [[ -f "${runtime}/${route}.pid" ]]; then
    pid=$(cat "${runtime}/${route}.pid")
    ps -o pid,ppid,stat,etime,%cpu,%mem,lstart,cmd -p "${pid}"
    pgrep -P "${pid}" |
      xargs -r ps -o pid,ppid,stat,etime,%cpu,%mem,lstart,cmd -p
  fi
  log="${runtime}/${route}.log"
  if [[ -f "${log}" ]]; then
    stat -c 'log_bytes=%s log_mtime=%y' "${log}"
    tail -n 24 "${log}"
  fi
done

echo "===== GPU assignment ====="
[[ -f "${runtime}/gpu_assignment.txt" ]] &&
  cat "${runtime}/gpu_assignment.txt"
echo "===== all GPUs ====="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu \
  --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name \
  --format=csv,noheader,nounits

echo "===== artifacts ====="
for model in "${baseline_model}" "${frozen_model}"; do
  if [[ -d "${model}" ]]; then
    echo "model=${model} safetensors=$(find "${model}" -maxdepth 1 -name '*.safetensors' | wc -l)"
  else
    echo "model_missing=${model}"
  fi
done
for result_root in "${baseline_results}" "${frozen_results}"; do
  if [[ -d "${result_root}" ]]; then
    echo "results=${result_root} result_json=$(find "${result_root}" -name '*_results.json' | wc -l) samples=$(find "${result_root}" -name '*_samples_*.jsonl' | wc -l)"
  else
    echo "results_missing=${result_root}"
  fi
done

echo "===== recent errors ====="
grep -HnEi 'Traceback|CUDA out of memory|OutOfMemory|No space left|Killed|FAILED exit=|RuntimeError|FileNotFoundError' \
  "${runtime}"/baseline.log "${runtime}"/frozen.log 2>/dev/null |
  tail -n 40 || true
