#!/usr/bin/env bash
# =============================================================================
# Watchdog for the two long text-T5 + fixed-OKVQA-ViT pruning/eval jobs.
#
# It checks every CHECK_INTERVAL_SEC seconds.  If a tmux session is missing and
# its full result set is not complete, it restarts the corresponding script with
# the same JOB_STAMP.  The worker scripts skip existing T5 checkpoints and evals
# that have already produced metrics.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT" || exit 1

CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-900}"
JOB_STAMP="${JOB_STAMP:-20260727_text_t5_fixed_okvqa_vit}"
SEED="${SEED:-42}"
CALIBS="${CALIBS:-mmbench mmmu okvqa mathvista}"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/lavis/output/BLIP2/text_t5_fixed_okvqa_vit_watchdog_${JOB_STAMP}_seed${SEED}}"
mkdir -p "$LOG_DIR"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-ecoflap}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  elif [[ -x "$HOME/miniconda3/envs/$CONDA_ENV_NAME/bin/python" ]]; then
    PYTHON_BIN="$HOME/miniconda3/envs/$CONDA_ENV_NAME/bin/python"
  elif [[ -x "$HOME/anaconda3/envs/$CONDA_ENV_NAME/bin/python" ]]; then
    PYTHON_BIN="$HOME/anaconda3/envs/$CONDA_ENV_NAME/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi

PURE_SCRIPT="$SCRIPT_DIR/run_pure_wanda_fourcalib_text_t5_fixed_okvqa_vit_fourbench.sh"
SPARSE_SCRIPT="$SCRIPT_DIR/run_sparsegpt_fourcalib_text_t5_fixed_okvqa_vit_fourbench.sh"
PURE_JSONL="$REPO_ROOT/lavis/output/BLIP2/pure_wanda_fourcalib_text_t5_fixed_okvqa_vit_${JOB_STAMP}_seed${SEED}.jsonl"
SPARSE_JSONL="$REPO_ROOT/lavis/output/BLIP2/sparsegpt_fourcalib_text_t5_fixed_okvqa_vit_${JOB_STAMP}_seed${SEED}.jsonl"

ts() {
  date "+%F %T"
}

source_conda() {
  if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
  elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
  fi
  if command -v conda >/dev/null 2>&1; then
    conda activate "$CONDA_ENV_NAME" || true
  fi
}

jsonl_done() {
  local jsonl="$1"
  local tag="$2"
  local bench="$3"
  "$PYTHON_BIN" - "$jsonl" "$tag" "$bench" <<'PY'
import json
import os
import sys

path, tag, bench = sys.argv[1:4]
if not os.path.isfile(path):
    raise SystemExit(1)
with open(path, "r", encoding="utf-8") as f:
    for line in f:
        try:
            row = json.loads(line)
        except Exception:
            continue
        if row.get("calib_tag") == tag and row.get("benchmark") == bench:
            raise SystemExit(0)
raise SystemExit(1)
PY
}

okvqa_done() {
  local job="$1"
  local p
  for p in \
    "$REPO_ROOT/lavis/output/BLIP2/OKVQA/$job/evaluate.txt" \
    "$REPO_ROOT/output/BLIP2/OKVQA/$job/evaluate.txt"; do
    [[ -f "$p" ]] || continue
    if grep -q "agg_metrics" "$p"; then
      return 0
    fi
  done
  return 1
}

method_done() {
  local method="$1"
  local jsonl="$2"
  local fixed_vit="$3"
  local calib
  local t5_stem
  local vit_stem
  local tag
  local ok_job
  vit_stem="$(basename "$fixed_vit" .pth)"
  for calib in $CALIBS; do
    if [[ "$method" == "pure_wanda" ]]; then
      t5_stem="pure_wanda_split_${calib}_text_t5only_${JOB_STAMP}_seed${SEED}"
      tag="pure_wanda_${calib}_text_t5_fixed_okvqa_vit_${JOB_STAMP}_seed${SEED}"
      ok_job="okvqa_eval_pure_wanda_${calib}_text_t5_fixed_okvqa_vit_${JOB_STAMP}_seed${SEED}"
    else
      t5_stem="sparsegpt_split_${calib}_text_t5only_${JOB_STAMP}_seed${SEED}"
      tag="sparsegpt_${calib}_text_t5_fixed_okvqa_vit_${JOB_STAMP}_seed${SEED}"
      ok_job="okvqa_eval_sparsegpt_${calib}_text_t5_fixed_okvqa_vit_${JOB_STAMP}_seed${SEED}"
    fi
    [[ -f "$REPO_ROOT/pruned_checkpoint/${t5_stem}.pth" ]] || return 1
    jsonl_done "$jsonl" "$tag" "MMBench" || return 1
    jsonl_done "$jsonl" "$tag" "MMMU" || return 1
    jsonl_done "$jsonl" "$tag" "MathVista_full_holdout" || return 1
    okvqa_done "$ok_job" || return 1
  done
  return 0
}

start_job() {
  local session="$1"
  local gpu="$2"
  local script="$3"
  local log="$4"
  local pid_file="$LOG_DIR/${session}.pid"
  local worker_cmd

  if command -v tmux >/dev/null 2>&1; then
    if tmux has-session -t "$session" 2>/dev/null; then
      echo "[$(ts)] $session is running"
      return 0
    fi
  elif [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
    echo "[$(ts)] $session is running pid=$(cat "$pid_file")"
    return 0
  fi

  echo "[$(ts)] starting $session on GPU $gpu"
  worker_cmd="
    source '$0' --source-conda-only
    cd '$REPO_ROOT'
    export CUDA_VISIBLE_DEVICES='$gpu'
    export JOB_STAMP='$JOB_STAMP'
    export SEED='$SEED'
    export CALIBS='$CALIBS'
    export APPEND_METRICS=1
    export SKIP_EXISTING_T5=1
    export RESUME_SKIP_DONE_EVALS=1
    bash '$script'
  "
  if command -v tmux >/dev/null 2>&1; then
    tmux new-session -d -s "$session" "bash -lc '$worker_cmd' >> '$log' 2>&1"
  else
    nohup bash -lc "$worker_cmd" >> "$log" 2>&1 < /dev/null &
    echo $! > "$pid_file"
  fi
}

if [[ "${1:-}" == "--source-conda-only" ]]; then
  source_conda
  return 0 2>/dev/null || exit 0
fi

[[ -f "$PURE_SCRIPT" ]] || { echo "[FATAL] missing script: $PURE_SCRIPT" >&2; exit 1; }
[[ -f "$SPARSE_SCRIPT" ]] || { echo "[FATAL] missing script: $SPARSE_SCRIPT" >&2; exit 1; }

PURE_VIT="${PURE_VIT:-/data/data2/mfs/2/ECoFLaP/LAVIS/pruned_checkpoint/pure_wanda_split_okvqa_image_vitonly_20260625_000939_seed42.pth}"
SPARSE_VIT="${SPARSE_VIT:-/data/data2/mfs/2/ECoFLaP/LAVIS/pruned_checkpoint/sparsegpt_split_okvqa_t5okvqa_image_vitonly_20260726_okvqa_text_hybrid_sparsegpt_seed42.pth}"
[[ -f "$PURE_VIT" ]] || { echo "[FATAL] missing pure Wanda fixed ViT: $PURE_VIT" >&2; exit 1; }
[[ -f "$SPARSE_VIT" ]] || { echo "[FATAL] missing SparseGPT fixed ViT: $SPARSE_VIT" >&2; exit 1; }

echo "[$(ts)] watchdog start"
echo "[$(ts)] LOG_DIR=$LOG_DIR"
echo "[$(ts)] JOB_STAMP=$JOB_STAMP SEED=$SEED CALIBS=$CALIBS"
if command -v tmux >/dev/null 2>&1; then
  echo "[$(ts)] process backend=tmux"
else
  echo "[$(ts)] process backend=nohup+pidfile"
fi

while true; do
  if method_done "pure_wanda" "$PURE_JSONL" "$PURE_VIT"; then
    echo "[$(ts)] pure_wanda complete"
  else
    start_job "codex_pure_wanda_text_t5_fixed_okvqa_vit" "0" "$PURE_SCRIPT" "$LOG_DIR/pure_wanda.log"
  fi

  if method_done "sparsegpt" "$SPARSE_JSONL" "$SPARSE_VIT"; then
    echo "[$(ts)] sparsegpt complete"
  else
    start_job "codex_sparsegpt_text_t5_fixed_okvqa_vit" "1" "$SPARSE_SCRIPT" "$LOG_DIR/sparsegpt.log"
  fi

  if method_done "pure_wanda" "$PURE_JSONL" "$PURE_VIT" && method_done "sparsegpt" "$SPARSE_JSONL" "$SPARSE_VIT"; then
    echo "[$(ts)] all jobs complete; watchdog exit"
    exit 0
  fi

  sleep "$CHECK_INTERVAL_SEC"
done
