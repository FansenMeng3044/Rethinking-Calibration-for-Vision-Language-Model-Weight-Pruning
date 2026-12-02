#!/usr/bin/env bash
# Run the two MathVista-text pruning/evaluation matrices sequentially on
# physical GPU 1. Wait while the GPU is occupied and retry non-zero exits.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
RUN_ROOT="${RUN_ROOT:-/data/data2/mfs/mathvista_text_t5_vit_matrix_20260727}"
RUN_STAMP="${RUN_STAMP:-20260727}"
GPU_INDEX="${GPU_INDEX:-1}"
GPU_MAX_USED_MB="${GPU_MAX_USED_MB:-1000}"
GPU_MAX_UTIL="${GPU_MAX_UTIL:-10}"
POLL_SECONDS="${POLL_SECONDS:-60}"
RETRY_SECONDS="${RETRY_SECONDS:-120}"

PURE_SCRIPT="$SCRIPT_DIR/run_pure_wanda_mathvista_text_t5_five_vit_fourbench.sh"
SPARSE_SCRIPT="$SCRIPT_DIR/run_sparsegpt_mathvista_text_t5_four_vit_fourbench.sh"
WATCHDOG_LOG="$RUN_ROOT/watchdog.log"

mkdir -p "$RUN_ROOT"
exec 9>"$RUN_ROOT/watchdog.lock"
if ! flock -n 9; then
  echo "[FATAL] another watchdog already holds $RUN_ROOT/watchdog.lock" >&2
  exit 1
fi

timestamp() {
  date '+%Y-%m-%d %H:%M:%S'
}

log() {
  echo "[$(timestamp)] $*" | tee -a "$WATCHDOG_LOG"
}

gpu_is_available() {
  local used
  local util
  local stats
  stats="$(nvidia-smi -i "$GPU_INDEX" \
    --query-gpu=memory.used,utilization.gpu \
    --format=csv,noheader,nounits 2>/dev/null)" || return 1
  IFS=',' read -r used util <<< "$stats"
  used="${used//[[:space:]]/}"
  util="${util//[[:space:]]/}"
  [[ "$used" =~ ^[0-9]+$ && "$util" =~ ^[0-9]+$ ]] || return 1
  (( used <= GPU_MAX_USED_MB && util <= GPU_MAX_UTIL ))
}

wait_for_gpu() {
  local checks=0
  while ! gpu_is_available; do
    checks=$((checks + 1))
    if (( checks == 1 || checks % 15 == 0 )); then
      local status
      status="$(nvidia-smi -i "$GPU_INDEX" \
        --query-gpu=memory.used,memory.free,utilization.gpu \
        --format=csv,noheader,nounits 2>/dev/null || echo unavailable)"
      log "GPU $GPU_INDEX busy; waiting. status=$status"
    fi
    sleep "$POLL_SECONDS"
  done
  log "GPU $GPU_INDEX is available."
}

run_stage() {
  local stage="$1"
  local script="$2"
  local done_file="$RUN_ROOT/${stage}.done"
  local stage_log="$RUN_ROOT/${stage}.log"
  local attempt=0
  local status

  if [[ -f "$done_file" ]]; then
    log "$stage already marked complete; skip."
    return 0
  fi

  while true; do
    wait_for_gpu
    attempt=$((attempt + 1))
    printf '%s\n' "$stage attempt=$attempt started=$(timestamp)" > "$RUN_ROOT/current_stage.txt"
    log "starting $stage attempt $attempt: $script"

    set +e
    CUDA_VISIBLE_DEVICES="$GPU_INDEX" \
    RUN_STAMP="$RUN_STAMP" \
    APPEND_METRICS=1 \
    SKIP_EXISTING_T5=1 \
    RESUME_SKIP_DONE_EVALS=1 \
      bash "$script" >> "$stage_log" 2>&1
    status=$?
    set -e

    if [[ "$status" -eq 0 ]]; then
      printf 'completed=%s\n' "$(timestamp)" > "$done_file"
      log "$stage completed successfully on attempt $attempt."
      return 0
    fi

    log "$stage exited with status $status on attempt $attempt; retrying in ${RETRY_SECONDS}s."
    tail -n 40 "$stage_log" > "$RUN_ROOT/${stage}_last_failure_tail.log" 2>/dev/null || true
    sleep "$RETRY_SECONDS"
  done
}

trap 'log "watchdog received termination signal"; exit 143' TERM INT

log "watchdog started; repo=$REPO_ROOT GPU=$GPU_INDEX"
run_stage "pure_wanda" "$PURE_SCRIPT"
run_stage "sparsegpt" "$SPARSE_SCRIPT"
printf 'completed=%s\n' "$(timestamp)" > "$RUN_ROOT/ALL_DONE"
rm -f "$RUN_ROOT/current_stage.txt"
log "all MathVista-text pruning, merge and evaluation jobs completed."
