#!/usr/bin/env bash
# =============================================================================
# SparseGPT experiment matrix:
#   1) extract MMBench question/options as a text-only calibration set;
#   2) prune only the Flan-T5/LLM weights with SparseGPT;
#   3) merge that one T5-only checkpoint with five existing ViT-only
#      checkpoints (CC3M, MMBench, MMMU, OKVQA, MathVista);
#   4) evaluate every merged checkpoint on MMBench, MMMU, OKVQA and MathVista.
#
# Default run from ECoFLaP/LAVIS:
#   CUDA_VISIBLE_DEVICES=1 \
#     bash scripts/blip2/run_sparsegpt_mmbench_text_t5_four_vit_fourbench.sh
#
# Reuse an existing MMBench-text T5 checkpoint:
#   RUN_PRUNE_T5=0 T5_MMBENCH_TEXT=/path/to/t5_only.pth \
#     bash scripts/blip2/run_sparsegpt_mmbench_text_t5_four_vit_fourbench.sh
#
# Path-only validation:
#   PRECHECK_ONLY=1 \
#     bash scripts/blip2/run_sparsegpt_mmbench_text_t5_four_vit_fourbench.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BASE="${BASE:-${AUTODL_TMP:-/data/data2/mfs}}"
CKPT_DIR="${CKPT_DIR:-$BASE/2/ECoFLaP/LAVIS/pruned_checkpoint}"
cd "$REPO_ROOT" || exit 1

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

MODEL_CACHE_ROOT="${MODEL_CACHE_ROOT:-$BASE/model_cache}"
ECOFLAP_ENV="${ECOFLAP_ENV:-$MODEL_CACHE_ROOT/ecoflap_model_env.sh}"
if [[ -f "$ECOFLAP_ENV" ]]; then
  set +u
  # shellcheck disable=SC1091
  source "$ECOFLAP_ENV"
  set -u
fi

PYTHON_BIN="${PYTHON_BIN:-${PYTHON:-/home/ub/miniconda3/envs/ecoflap/bin/python}}"
if [[ -x "$PYTHON_BIN" ]]; then
  export PYTHON="$PYTHON_BIN"
  export PATH="$(dirname "$PYTHON_BIN"):$PATH"
fi
PYTHON="${PYTHON:-python}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$MODEL_CACHE_ROOT/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export TORCH_HOME="${TORCH_HOME:-$MODEL_CACHE_ROOT/torch}"

_resolve_hub_snapshot_dir() {
  local repo_dir="$1"
  [[ -d "$repo_dir/snapshots" ]] || { echo ""; return 0; }
  find "$repo_dir/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | head -1
}

HUB_ROOT="$HUGGINGFACE_HUB_CACHE"
if [[ -z "${BERT_BASE_UNCASED_SNAPSHOT:-}" ]]; then
  BERT_BASE_UNCASED_SNAPSHOT="$(_resolve_hub_snapshot_dir "$HUB_ROOT/models--bert-base-uncased")"
fi
if [[ -z "${FLAN_T5_XL_SNAPSHOT:-}" ]]; then
  FLAN_T5_XL_SNAPSHOT="$(_resolve_hub_snapshot_dir "$HUB_ROOT/models--google--flan-t5-xl")"
fi
export BERT_BASE_UNCASED_SNAPSHOT
export FLAN_T5_XL_SNAPSHOT

BLIP2_PRETRAINED="${BLIP2_PRETRAINED:-$TORCH_HOME/hub/checkpoints/blip2_pretrained_flant5xl.pth}"
if [[ ! -f "$BLIP2_PRETRAINED" ]]; then
  BLIP2_PRETRAINED="$MODEL_CACHE_ROOT/torch/hub/checkpoints/blip2_pretrained_flant5xl.pth"
fi
export BLIP2_PRETRAINED

SEED="${SEED:-42}"
NUM_DATA="${NUM_DATA:-128}"
NUM_DATA_FIRST_STAGE="${NUM_DATA_FIRST_STAGE:-$NUM_DATA}"
PRUNING_CALIB_BATCH="${PRUNING_CALIB_BATCH:-${BS:-8}}"
T5_SPEC="${T5_SPEC:-${T5_PRUNE_SPEC:-24-0.5-1.0-1.0}}"
SCORE_METHOD="${SCORE_METHOD:-MEZO-GradOnly_sum}"
MAX_SPARSITY_PER_LAYER="${MAX_SPARSITY_PER_LAYER:-0.6}"
RUN_STAMP="${RUN_STAMP:-20260727}"
RUN_PRUNE_T5="${RUN_PRUNE_T5:-1}"
RUN_MERGE="${RUN_MERGE:-1}"
RUN_EVAL="${RUN_EVAL:-1}"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"
SKIP_EXISTING_T5="${SKIP_EXISTING_T5:-1}"
RESUME_SKIP_DONE_EVALS="${RESUME_SKIP_DONE_EVALS:-1}"
APPEND_METRICS="${APPEND_METRICS:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-2}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-29930}"
RUN_ONLY_SOURCE="${RUN_ONLY_SOURCE:-}"

SCRIPT_LOCK="${SCRIPT_LOCK:-$REPO_ROOT/lavis/output/BLIP2/sparsegpt_mmbench_text_t5_four_vit_${RUN_STAMP}_seed${SEED}.lock}"
if [[ "${DISABLE_SCRIPT_LOCK:-0}" != "1" ]]; then
  mkdir -p "$(dirname "$SCRIPT_LOCK")"
  if command -v flock >/dev/null 2>&1; then
    exec 9>"$SCRIPT_LOCK"
    flock 9
    echo "[INFO] acquired script lock: $SCRIPT_LOCK"
  else
    echo "[WARN] flock not found; continuing without script lock" >&2
  fi
fi

CFG_T5_BASE="${CFG_T5_BASE:-$REPO_ROOT/lavis/projects/blip2/eval/t5_c4_text_prune_calib.yaml}"
MMBENCH_CALIB_JSON="${MMBENCH_CALIB_JSON:-$BASE/MMBench_calibration/mmbench_calibration_train.json}"
SPLIT_DATA_DIR="${SPLIT_DATA_DIR:-$REPO_ROOT/lavis/output/BLIP2/runtime_calib_splits}"
TEXT_JSON="${TEXT_JSON:-$SPLIT_DATA_DIR/sparsegpt_mmbench_${RUN_STAMP}_seed${SEED}_text_only.json}"
TEXT_MANIFEST="${TEXT_MANIFEST:-$SPLIT_DATA_DIR/sparsegpt_mmbench_${RUN_STAMP}_seed${SEED}_manifest.json}"

T5_JOB_ID="sparsegpt_split_mmbench_text_t5only_${RUN_STAMP}_seed${SEED}"
T5_DEFAULT="$REPO_ROOT/pruned_checkpoint/${T5_JOB_ID}.pth"
T5_MMBENCH_TEXT="${T5_MMBENCH_TEXT:-$T5_DEFAULT}"

SOURCES=(cc3m mmbench mmmu okvqa mathvista)
VIT_CKPTS=(
  "${VIT_CC3M:-$CKPT_DIR/sparsegpt_split_cc3m_t5okvqa_image_vitonly_20260726_okvqa_text_hybrid_sparsegpt_seed42.pth}"
  "${VIT_MMBENCH:-$CKPT_DIR/sparsegpt_split_mmbench_t5okvqa_image_vitonly_20260726_okvqa_text_hybrid_sparsegpt_seed42.pth}"
  "${VIT_MMMU:-$CKPT_DIR/sparsegpt_split_mmmu_t5okvqa_image_vitonly_20260726_okvqa_text_hybrid_sparsegpt_seed42.pth}"
  "${VIT_OKVQA:-$CKPT_DIR/sparsegpt_split_okvqa_t5okvqa_image_vitonly_20260726_okvqa_text_hybrid_sparsegpt_seed42.pth}"
  "${VIT_MATHVISTA:-$CKPT_DIR/sparsegpt_split_mathvista_t5okvqa_image_vitonly_20260726_okvqa_text_hybrid_sparsegpt_seed42.pth}"
)

OUT_DIR="${OUT_DIR:-$REPO_ROOT/pruned_checkpoint/sparsegpt_mmbench_text_t5_four_vit_${RUN_STAMP}_seed${SEED}}"
OUT_JSONL="${OUT_JSONL:-$REPO_ROOT/lavis/output/BLIP2/sparsegpt_mmbench_text_t5_four_vit_${RUN_STAMP}_seed${SEED}.jsonl}"

mkdir -p "$SPLIT_DATA_DIR" "$OUT_DIR" "$(dirname "$OUT_JSONL")" \
  "$HF_HOME/hub" "$HF_HOME/transformers" "$TORCH_HOME/hub/checkpoints"

if (( NUM_DATA % PRUNING_CALIB_BATCH != 0 )); then
  echo "[FATAL] NUM_DATA ($NUM_DATA) must be divisible by PRUNING_CALIB_BATCH ($PRUNING_CALIB_BATCH)." >&2
  exit 1
fi

_require_file() {
  local label="$1"
  local path="$2"
  [[ -f "$path" ]] || { echo "[FATAL] missing $label: $path" >&2; exit 1; }
}

_preflight() {
  [[ -x "$PYTHON" || -n "$(command -v "$PYTHON" 2>/dev/null)" ]] || {
    echo "[FATAL] Python is not executable/found: $PYTHON" >&2
    exit 1
  }
  _require_file "MMBench calibration JSON" "$MMBENCH_CALIB_JSON"
  _require_file "four-benchmark merge/eval runner" "$SCRIPT_DIR/run_ecoflap_split_merge_eval_fourbench.sh"
  for i in "${!SOURCES[@]}"; do
    _require_file "${SOURCES[$i]} ViT checkpoint" "${VIT_CKPTS[$i]}"
  done
  if [[ "$RUN_PRUNE_T5" == "1" ]]; then
    _require_file "dense BLIP2 checkpoint" "$BLIP2_PRETRAINED"
    _require_file "T5 text-pruning config" "$CFG_T5_BASE"
    [[ -d "${FLAN_T5_XL_SNAPSHOT:-}" ]] || {
      echo "[FATAL] flan-t5-xl snapshot not found; set HF_HOME or FLAN_T5_XL_SNAPSHOT." >&2
      exit 1
    }
  else
    _require_file "reused MMBench-text T5 checkpoint" "$T5_MMBENCH_TEXT"
  fi
}

_write_text_only_json() {
  "$PYTHON" - "$MMBENCH_CALIB_JSON" "$TEXT_JSON" "$TEXT_MANIFEST" "$NUM_DATA" <<'PY'
import json
import os
import sys

raw_json, text_json, manifest_json, num_data = sys.argv[1:5]
num_data = int(num_data)

def to_text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return " ".join(filter(None, (to_text(item) for item in value))).strip()
    if isinstance(value, dict):
        return "\n".join(
            f"{key}. {text}" for key, val in value.items()
            if (text := to_text(val))
        ).strip()
    return str(value).strip()

with open(raw_json, "r", encoding="utf-8") as handle:
    rows = json.load(handle)
if not isinstance(rows, list) or len(rows) < num_data:
    raise SystemExit(f"[FATAL] {raw_json} must contain at least {num_data} rows")

out_rows = []
field_counts = {}
for index, row in enumerate(rows[:num_data]):
    if not isinstance(row, dict):
        raise SystemExit(f"[FATAL] row {index} is not an object")
    selected = ""
    selected_field = ""
    for field in ("question", "query", "prompt", "text", "caption", "text_input", "output"):
        selected = to_text(row.get(field))
        if selected:
            selected_field = field
            break
    if not selected:
        raise SystemExit(f"[FATAL] row {index} has no usable text/question field")

    parts = [selected]
    hint = to_text(row.get("hint"))
    if hint and "hint:" not in selected.lower():
        parts.append("Hint: " + hint)
    for key in ("options", "choices"):
        options = to_text(row.get(key))
        if options and options not in selected:
            parts.append(options)
    for letter in "ABCDEFG":
        option = to_text(row.get(letter))
        if option and f"{letter}." not in selected:
            parts.append(f"{letter}. {option}")

    field_counts[selected_field] = field_counts.get(selected_field, 0) + 1
    out_rows.append({"text": "\n".join(parts)})

os.makedirs(os.path.dirname(os.path.abspath(text_json)), exist_ok=True)
with open(text_json, "w", encoding="utf-8") as handle:
    json.dump(out_rows, handle, ensure_ascii=False, indent=2)
    handle.write("\n")
with open(manifest_json, "w", encoding="utf-8") as handle:
    json.dump(
        {
            "calibration": "mmbench",
            "mode": "text_only",
            "raw_json": raw_json,
            "text_json": text_json,
            "num_data": num_data,
            "text_field_counts": field_counts,
        },
        handle,
        ensure_ascii=False,
        indent=2,
    )
    handle.write("\n")
print(f"[OK] wrote {len(out_rows)} MMBench text-only rows -> {text_json}")
print(f"[OK] selected fields: {field_counts}")
PY
}

_prune_t5() {
  if [[ "$RUN_PRUNE_T5" == "1" ]]; then
    T5_MMBENCH_TEXT="$T5_DEFAULT"
    if [[ "$SKIP_EXISTING_T5" == "1" && -f "$T5_MMBENCH_TEXT" ]]; then
      echo "[INFO] reuse existing SparseGPT MMBench-text T5: $T5_MMBENCH_TEXT"
      return 0
    fi
    _write_text_only_json
    echo "========== prune MMBench text -> T5 only | SparseGPT =========="
    "$PYTHON" evaluate_blip.py \
      --cfg-path "$CFG_T5_BASE" \
      --options "model.pretrained=${BLIP2_PRETRAINED}" \
      --prune_calib_mode t5_c4_text \
      --importance_scope llm_only \
      --c4_calib_json "$TEXT_JSON" \
      --no_prune_vit \
      --pruning_method blipt5_sparsegpt_pruner \
      --t5_prune_spec "$T5_SPEC" \
      --score_method "$SCORE_METHOD" \
      --max_sparsity_per_layer "$MAX_SPARSITY_PER_LAYER" \
      --num_data "$NUM_DATA" \
      --num_data_first_stage "$NUM_DATA_FIRST_STAGE" \
      --prunining_dataset_batch_size "$PRUNING_CALIB_BATCH" \
      --job_id "$T5_JOB_ID" \
      --save_pruned_model
  else
    echo "[INFO] RUN_PRUNE_T5=0; reuse T5 checkpoint: $T5_MMBENCH_TEXT"
  fi
  _require_file "MMBench-text T5 checkpoint" "$T5_MMBENCH_TEXT"
}

_jsonl_benchmark_done() {
  local tag="$1"
  local benchmark="$2"
  "$PYTHON" - "$OUT_JSONL" "$tag" "$benchmark" <<'PY'
import json
import os
import sys

path, tag, benchmark = sys.argv[1:4]
if not os.path.isfile(path):
    raise SystemExit(1)
with open(path, "r", encoding="utf-8") as handle:
    for line in handle:
        try:
            row = json.loads(line)
        except Exception:
            continue
        if row.get("calib_tag") == tag and row.get("benchmark") == benchmark:
            raise SystemExit(0)
raise SystemExit(1)
PY
}

_okvqa_done() {
  local job="$1"
  local path
  for path in \
    "$REPO_ROOT/lavis/output/BLIP2/OKVQA/$job/evaluate.txt" \
    "$REPO_ROOT/output/BLIP2/OKVQA/$job/evaluate.txt"; do
    [[ -f "$path" ]] || continue
    grep -q "agg_metrics" "$path" && return 0
  done
  return 1
}

_merge_and_eval_one() {
  local source="$1"
  local vit_ckpt="$2"
  local t5_stem
  local vit_stem
  local merged
  local eval_tag
  local okvqa_job
  local eval_port
  local skip_mmbench=0
  local skip_mmmu=0
  local skip_okvqa=0
  local skip_mathvista=0

  t5_stem="$(basename "$T5_MMBENCH_TEXT" .pth)"
  vit_stem="$(basename "$vit_ckpt" .pth)"
  merged="$OUT_DIR/merged_${t5_stem}__vit_${vit_stem}.pth"
  eval_tag="merged_split_${t5_stem}__${vit_stem}"
  okvqa_job="okvqa_eval_sg_mmbench_text_${source}_${RUN_STAMP}_s${SEED}"
  eval_port=$((MASTER_PORT_BASE + EVAL_RUN_INDEX))
  EVAL_RUN_INDEX=$((EVAL_RUN_INDEX + 1))

  if [[ "$RESUME_SKIP_DONE_EVALS" == "1" ]]; then
    _jsonl_benchmark_done "$eval_tag" "MMBench" && skip_mmbench=1
    _jsonl_benchmark_done "$eval_tag" "MMMU" && skip_mmmu=1
    _jsonl_benchmark_done "$eval_tag" "MathVista_full_holdout" && skip_mathvista=1
    _okvqa_done "$okvqa_job" && skip_okvqa=1
  fi

  if [[ "$RUN_EVAL" == "1" && -f "$merged" &&
        "$skip_mmbench" == "1" && "$skip_mmmu" == "1" &&
        "$skip_okvqa" == "1" && "$skip_mathvista" == "1" ]]; then
    echo "[INFO] all four evals already done: $eval_tag"
    return 0
  fi

  local run_merge="$RUN_MERGE"
  if [[ "$run_merge" == "1" && -f "$merged" ]]; then
    run_merge=0
  fi
  if [[ "$run_merge" != "1" && "$RUN_EVAL" == "1" && ! -f "$merged" ]]; then
    echo "[FATAL] RUN_MERGE=0 but merged checkpoint is missing: $merged" >&2
    exit 1
  fi

  echo ""
  echo "############################################################"
  echo "## SparseGPT MMBench-text T5 + ${source} ViT"
  echo "## resume: MMBench=$skip_mmbench MMMU=$skip_mmmu OKVQA=$skip_okvqa MathVista=$skip_mathvista"
  echo "## merge:  RUN_MERGE=$run_merge"
  echo "############################################################"
  CKPT_T5_ONLY="$T5_MMBENCH_TEXT" \
  CKPT_VIT_ONLY="$vit_ckpt" \
  MERGED_CKPT="$merged" \
  RUN_MERGE="$run_merge" \
  RUN_EVAL="$RUN_EVAL" \
  EVAL_BATCH_SIZE="$EVAL_BATCH_SIZE" \
  MASTER_PORT="$eval_port" \
  LAVIS_METRICS_JSONL="$OUT_JSONL" \
  LAVIS_EVAL_CALIB_TAG="$eval_tag" \
  EVAL_JOB_OKVQA="$okvqa_job" \
  SKIP_MMBENCH="$skip_mmbench" \
  SKIP_MMMU="$skip_mmmu" \
  SKIP_OKVQA="$skip_okvqa" \
  SKIP_MATHVISTA="$skip_mathvista" \
    bash "$SCRIPT_DIR/run_ecoflap_split_merge_eval_fourbench.sh"
}

_preflight
echo "[OK] preflight passed: SparseGPT MMBench-text + five ViTs"
if [[ "$PRECHECK_ONLY" == "1" ]]; then
  exit 0
fi

if [[ "$APPEND_METRICS" != "1" ]]; then
  : > "$OUT_JSONL"
else
  touch "$OUT_JSONL"
fi

echo "[INFO] GPU:             CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "[INFO] T5 output/reuse: $T5_MMBENCH_TEXT"
echo "[INFO] merged outputs:  $OUT_DIR"
echo "[INFO] metrics:         $OUT_JSONL"
_prune_t5

EVAL_RUN_INDEX=0
for i in "${!SOURCES[@]}"; do
  if [[ -n "$RUN_ONLY_SOURCE" && "${SOURCES[$i]}" != "$RUN_ONLY_SOURCE" ]]; then
    echo "[SKIP] RUN_ONLY_SOURCE=$RUN_ONLY_SOURCE; skip ${SOURCES[$i]}"
    continue
  fi
  _merge_and_eval_one "${SOURCES[$i]}" "${VIT_CKPTS[$i]}"
done

echo ""
echo "########## DONE: SparseGPT MMBench-text T5 + five ViTs ##########"
echo "  T5 checkpoint:      $T5_MMBENCH_TEXT"
echo "  merged checkpoints: $OUT_DIR"
echo "  metrics JSONL:      $OUT_JSONL"
