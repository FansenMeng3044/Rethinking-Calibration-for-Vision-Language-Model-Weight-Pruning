#!/usr/bin/env bash
export CALIBRATION_PARTITION_MANIFEST="${CALIBRATION_PARTITION_MANIFEST:-/private/workspace/hycui/mfs/calibration_partitions_20261202_v2/partitions.json}"
# Run dense BLIP2-T5 on MMBench / MMMU / OKVQA / MathVista.
# Safe to restart: completed JSONL/evaluate.txt outputs are skipped by default.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT" || exit 1

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

JOB_STAMP="${JOB_STAMP:-$(date +%Y%m%d_%H%M%S)}"
SEED="${SEED:-42}"
TAG="${DENSE_TAG:-dense_blip2t5_${JOB_STAMP}_seed${SEED}}"

MODEL_CACHE_ROOT="${MODEL_CACHE_ROOT:-/data/data2/mfs/model_cache}"
ECOFLAP_ENV="${ECOFLAP_ENV:-${MODEL_CACHE_ROOT}/ecoflap_model_env.sh}"
if [[ -f "$ECOFLAP_ENV" ]]; then
  set +u
  # shellcheck disable=SC1090
  source "$ECOFLAP_ENV"
  set -u
fi

if [[ -z "${HF_HOME:-}" ]]; then
  if [[ -d "${MODEL_CACHE_ROOT}/huggingface/hub" ]]; then
    export HF_HOME="${MODEL_CACHE_ROOT}/huggingface"
  else
    export HF_HOME="${HOME}/.cache/huggingface"
  fi
fi
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HUGGINGFACE_HUB_CACHE}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

export TORCH_HOME="${TORCH_HOME:-${MODEL_CACHE_ROOT}/torch}"
if [[ -z "${EVA_VIT_G_PTH:-}" && -f "${TORCH_HOME}/hub/checkpoints/eva_vit_g.pth" ]]; then
  export EVA_VIT_G_PTH="${TORCH_HOME}/hub/checkpoints/eva_vit_g.pth"
fi

if [[ -n "${PYTHON_BIN:-}" ]]; then
  :
elif [[ -x "/home/ub/miniconda3/envs/ecoflap/bin/python" ]]; then
  PYTHON_BIN="/home/ub/miniconda3/envs/ecoflap/bin/python"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  echo "[FATAL] python/python3 not found" >&2
  exit 1
fi

DENSE_CKPT="${DENSE_CKPT:-${TORCH_HOME}/hub/checkpoints/blip2_pretrained_flant5xl.pth}"
MMBENCH_ROOT="${MMBENCH_ROOT:-/data/data2/mfs/MMBench_eval}"
MMMU_ROOT="${MMMU_ROOT:-/data/data2/mfs/MMMU_single_image}"
MATHVISTA_EVAL_JSON="${MATHVISTA_EVAL_JSON:-${CALIBRATION_PARTITION_MANIFEST%/*}/evaluation/mathvista_parent.parquet}"
OKVQA_CFG="${OKVQA_CFG:-$REPO_ROOT/lavis/projects/blip2/eval/okvqa_zeroshot_flant5xl_eval_overall.yaml}"

EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-2}"
MMBENCH_SPLIT="${MMBENCH_SPLIT:-dev}"
MMMU_SPLIT="${MMMU_SPLIT:-test}"
MASTER_PORT="${MASTER_PORT:-29680}"
RESUME_SKIP_DONE_EVALS="${RESUME_SKIP_DONE_EVALS:-1}"

OUT_JSONL="${OUT_JSONL:-$REPO_ROOT/lavis/output/BLIP2/dense_blip2t5_fourbench_${JOB_STAMP}_seed${SEED}.jsonl}"
OKVQA_JOB="${OKVQA_JOB:-okvqa_eval_${TAG}}"
OKVQA_EVAL_TXT="$REPO_ROOT/lavis/output/BLIP2/OKVQA/${OKVQA_JOB}/evaluate.txt"

mkdir -p "$(dirname "$OUT_JSONL")" "$REPO_ROOT/lavis/output/BLIP2/OKVQA"

check_file() {
  if [[ ! -f "$1" ]]; then
    echo "[FATAL] missing file: $1" >&2
    exit 1
  fi
}

check_dir() {
  if [[ ! -d "$1" ]]; then
    echo "[FATAL] missing directory: $1" >&2
    exit 1
  fi
}

jsonl_done() {
  local bench="$1"
  [[ "$RESUME_SKIP_DONE_EVALS" == "1" && -f "$OUT_JSONL" ]] || return 1
  "$PYTHON_BIN" - "$OUT_JSONL" "$TAG" "$bench" <<'PY'
import json
import sys

path, tag, bench = sys.argv[1:4]
done = False
try:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("calib_tag") == tag and row.get("benchmark") == bench:
                done = True
                break
except FileNotFoundError:
    pass
sys.exit(0 if done else 1)
PY
}

okvqa_done() {
  [[ "$RESUME_SKIP_DONE_EVALS" == "1" && -s "$OKVQA_EVAL_TXT" ]]
}

echo "[INFO] dense BLIP2-T5 fourbench"
echo "[INFO] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "[INFO] DENSE_CKPT=$DENSE_CKPT"
echo "[INFO] TAG=$TAG"
echo "[INFO] OUT_JSONL=$OUT_JSONL"
echo "[INFO] OKVQA_EVAL_TXT=$OKVQA_EVAL_TXT"
echo "[INFO] MMBENCH_ROOT=$MMBENCH_ROOT"
echo "[INFO] MMMU_ROOT=$MMMU_ROOT"
echo "[INFO] MATHVISTA_EVAL_JSON=$MATHVISTA_EVAL_JSON"
echo "[INFO] OKVQA_CFG=$OKVQA_CFG"

check_file "$DENSE_CKPT"
check_dir "$MMBENCH_ROOT"
check_dir "$MMMU_ROOT"
check_file "$MATHVISTA_EVAL_JSON"
check_file "$OKVQA_CFG"

export LAVIS_METRICS_JSONL="$OUT_JSONL"
export LAVIS_EVAL_CALIB_TAG="$TAG"

run_mmbench() {
  if jsonl_done "MMBench"; then
    echo "[SKIP] MMBench already in $OUT_JSONL"
    return
  fi
  echo ""
  echo "========== Dense MMBench ($MMBENCH_ROOT, split=$MMBENCH_SPLIT) =========="
  export LAVIS_METRICS_BENCHMARK="MMBench"
  "$PYTHON_BIN" scripts/blip2/mmmu_eval_by_discipline.py \
    --mmmu_root "$MMBENCH_ROOT" \
    --split "$MMBENCH_SPLIT" \
    --ckpt "$DENSE_CKPT" \
    --batch_size "$EVAL_BATCH_SIZE" \
    --device cuda \
    --overall_only
}

run_mmmu() {
  if jsonl_done "MMMU"; then
    echo "[SKIP] MMMU already in $OUT_JSONL"
    return
  fi
  echo ""
  echo "========== Dense MMMU ($MMMU_ROOT, split=$MMMU_SPLIT) =========="
  export LAVIS_METRICS_BENCHMARK="MMMU"
  "$PYTHON_BIN" scripts/blip2/mmmu_eval_by_discipline.py \
    --mmmu_root "$MMMU_ROOT" \
    --split "$MMMU_SPLIT" \
    --ckpt "$DENSE_CKPT" \
    --batch_size "$EVAL_BATCH_SIZE" \
    --device cuda \
    --overall_only
}

run_okvqa() {
  if okvqa_done; then
    echo "[SKIP] OKVQA already has $OKVQA_EVAL_TXT"
    return
  fi
  echo ""
  echo "========== Dense OKVQA ($OKVQA_CFG) =========="
  local port="$MASTER_PORT"
  MASTER_PORT=$((MASTER_PORT + 1))
  "$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=1 --master_port="$port" original_evaluate.py \
    --cfg-path "$OKVQA_CFG" \
    --job_id "$OKVQA_JOB" \
    --options run.num_workers=0
}

run_mathvista() {
  if jsonl_done "MathVista_full_holdout"; then
    echo "[SKIP] MathVista_full_holdout already in $OUT_JSONL"
    return
  fi
  echo ""
  echo "========== Dense MathVista MC ($MATHVISTA_EVAL_JSON) =========="
  export LAVIS_METRICS_BENCHMARK="MathVista_full_holdout"
  "$PYTHON_BIN" scripts/blip2/mathvista_mc_eval.py \
    --eval_json "$MATHVISTA_EVAL_JSON" \
    --ckpt "$DENSE_CKPT" \
    --batch_size "$EVAL_BATCH_SIZE" \
    --device cuda
}

if [[ "${SKIP_MMBENCH:-0}" != "1" ]]; then run_mmbench; else echo "[SKIP] MMBench"; fi
if [[ "${SKIP_MMMU:-0}" != "1" ]]; then run_mmmu; else echo "[SKIP] MMMU"; fi
if [[ "${SKIP_OKVQA:-0}" != "1" ]]; then run_okvqa; else echo "[SKIP] OKVQA"; fi
if [[ "${SKIP_MATHVISTA:-0}" != "1" ]]; then run_mathvista; else echo "[SKIP] MathVista"; fi

echo ""
echo "########## DONE: dense BLIP2-T5 fourbench ##########"
echo "  metrics jsonl: $OUT_JSONL"
echo "  okvqa eval:    $OKVQA_EVAL_TXT"
