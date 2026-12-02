#!/usr/bin/env bash
# =============================================================================
# SparseGPT: four text-only calibration sets -> T5-only checkpoints, then merge
# every T5 with one fixed OKVQA image-only ViT checkpoint and run four evals.
#
# Default calibration sets:
#   mmbench / mmmu / okvqa / mathvista
#
# This script only prunes the LLM/T5 side:
#   --prune_calib_mode t5_c4_text
#   --importance_scope llm_only
#   --no_prune_vit
#
# The ViT side is fixed by default:
#   sparsegpt_split_okvqa_t5okvqa_image_vitonly_20260726_okvqa_text_hybrid_sparsegpt_seed42.pth
#
# Usage from ECoFLaP/LAVIS:
#   bash scripts/blip2/run_sparsegpt_fourcalib_text_t5_fixed_okvqa_vit_fourbench.sh
#
# Common overrides:
#   CUDA_VISIBLE_DEVICES=1
#   CALIBS="mmbench mmmu"
#   RUN_PRUNE_T5=0
#   RUN_EVAL=0
#   VIT_FIXED=/path/to/vit_only.pth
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
ECOFLAP_ENV="${ECOFLAP_ENV:-${MODEL_CACHE_ROOT}/ecoflap_model_env.sh}"
if [[ -f "$ECOFLAP_ENV" ]]; then
  set +u
  # shellcheck disable=SC1091
  source "$ECOFLAP_ENV"
  set -u
fi

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$MODEL_CACHE_ROOT/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

export TORCH_HOME="${TORCH_HOME:-$MODEL_CACHE_ROOT/torch}"
mkdir -p "$HF_HOME/hub" "$HF_HOME/transformers" "$TORCH_HOME/hub/checkpoints" \
  "$REPO_ROOT/pruned_checkpoint" "$REPO_ROOT/lavis/output/BLIP2" 2>/dev/null || true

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
JOB_STAMP="${JOB_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_PRUNE_T5="${RUN_PRUNE_T5:-1}"
RUN_EVAL="${RUN_EVAL:-1}"
APPEND_METRICS="${APPEND_METRICS:-1}"
SKIP_EXISTING_T5="${SKIP_EXISTING_T5:-1}"
RESUME_SKIP_DONE_EVALS="${RESUME_SKIP_DONE_EVALS:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-2}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-29620}"

CFG_T5_BASE="${CFG_T5_BASE:-$REPO_ROOT/lavis/projects/blip2/eval/t5_c4_text_prune_calib.yaml}"
SPLIT_DATA_DIR="${SPLIT_DATA_DIR:-$REPO_ROOT/lavis/output/BLIP2/runtime_calib_splits}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/pruned_checkpoint/sparsegpt_fourcalib_text_t5_fixed_okvqa_vit_${JOB_STAMP}_seed${SEED}}"
OUT_JSONL="${OUT_JSONL:-$REPO_ROOT/lavis/output/BLIP2/sparsegpt_fourcalib_text_t5_fixed_okvqa_vit_${JOB_STAMP}_seed${SEED}.jsonl}"
VIT_FIXED="${VIT_FIXED:-$CKPT_DIR/sparsegpt_split_okvqa_t5okvqa_image_vitonly_20260726_okvqa_text_hybrid_sparsegpt_seed42.pth}"
CALIBS="${CALIBS:-mmbench mmmu okvqa mathvista}"

mkdir -p "$SPLIT_DATA_DIR" "$OUT_DIR" "$(dirname "$OUT_JSONL")"

if (( NUM_DATA % PRUNING_CALIB_BATCH != 0 )); then
  echo "[FATAL] NUM_DATA ($NUM_DATA) must be divisible by PRUNING_CALIB_BATCH ($PRUNING_CALIB_BATCH)." >&2
  exit 1
fi

_raw_json_for_calib() {
  local calib="$1"
  case "$calib" in
    mmbench)   echo "${MMBENCH_CALIB_JSON:-$BASE/MMBench_calibration/mmbench_calibration_train.json}" ;;
    mmmu)      echo "${MMMU_CALIB_JSON:-$BASE/MMMU_calibration/mmmu_calibration_train.json}" ;;
    okvqa)     echo "${OKVQA_CALIB_JSON:-$BASE/datasets/okvqa/annotations/okvqa_train.json}" ;;
    mathvista) echo "${MATHVISTA_CALIB_JSON:-$BASE/MathVista_calibration/mathvista_calibration_train.json}" ;;
    *)
      echo "[FATAL] unknown calibration set: $calib" >&2
      return 1
      ;;
  esac
}

_write_text_only_json() {
  local raw_json="$1"
  local text_json="$2"
  local manifest_json="$3"
  local calib="$4"
  python - "$raw_json" "$text_json" "$manifest_json" "$NUM_DATA" "$calib" <<'PY'
import json
import os
import sys

raw_json, text_json, manifest_json, num_data, calib = sys.argv[1:6]
num_data = int(num_data)

def value_to_text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return " ".join(value_to_text(v) for v in value if value_to_text(v)).strip()
    if isinstance(value, dict):
        parts = []
        for key, val in value.items():
            txt = value_to_text(val)
            if txt:
                parts.append(f"{key}. {txt}")
        return "\n".join(parts).strip()
    return str(value).strip()

def build_text(row):
    fields = ("text", "caption", "text_input", "question", "prompt", "query", "output")
    selected = ""
    selected_field = ""
    for field in fields:
        if field in row:
            selected = value_to_text(row.get(field))
            if selected:
                selected_field = field
                break
    if not selected:
        raise ValueError("missing text/caption/question field")

    parts = [selected]
    hint = value_to_text(row.get("hint"))
    if hint and "hint:" not in selected.lower():
        parts.append("Hint: " + hint)

    for opt_key in ("options", "choices"):
        opt_text = value_to_text(row.get(opt_key))
        if opt_text and opt_text not in selected:
            parts.append(opt_text)

    for letter in "ABCDEFG":
        opt = value_to_text(row.get(letter))
        if opt and f"{letter}." not in selected:
            parts.append(f"{letter}. {opt}")
    return "\n".join(parts).strip(), selected_field

if not os.path.isfile(raw_json):
    raise SystemExit(f"[FATAL] calibration JSON not found: {raw_json}")
with open(raw_json, "r", encoding="utf-8") as f:
    rows = json.load(f)
if not isinstance(rows, list) or len(rows) < num_data:
    raise SystemExit(f"[FATAL] {raw_json} must be a JSON list with at least {num_data} rows")

out_rows = []
field_counts = {}
for i, row in enumerate(rows[:num_data]):
    if not isinstance(row, dict):
        raise SystemExit(f"[FATAL] row {i} is not an object")
    try:
        text, field = build_text(row)
    except ValueError as exc:
        raise SystemExit(f"[FATAL] row {i}: {exc}") from exc
    if not text:
        raise SystemExit(f"[FATAL] row {i}: empty extracted text")
    field_counts[field] = field_counts.get(field, 0) + 1
    out_rows.append({"text": text})

os.makedirs(os.path.dirname(os.path.abspath(text_json)), exist_ok=True)
with open(text_json, "w", encoding="utf-8") as f:
    json.dump(out_rows, f, ensure_ascii=False, indent=2)
    f.write("\n")
with open(manifest_json, "w", encoding="utf-8") as f:
    json.dump(
        {
            "calib": calib,
            "raw_json": raw_json,
            "text_json": text_json,
            "num_data": num_data,
            "text_field_counts": field_counts,
        },
        f,
        ensure_ascii=False,
        indent=2,
    )
    f.write("\n")
print(f"[OK] {calib}: wrote text-only calibration {text_json}")
print(f"[OK] {calib}: text fields {field_counts}")
PY
}

_preflight_global() {
  [[ -f "$BLIP2_PRETRAINED" ]] || { echo "[FATAL] BLIP2_PRETRAINED not found: $BLIP2_PRETRAINED" >&2; exit 1; }
  [[ -f "$CFG_T5_BASE" ]] || { echo "[FATAL] CFG_T5_BASE not found: $CFG_T5_BASE" >&2; exit 1; }
  [[ -f "$VIT_FIXED" ]] || { echo "[FATAL] fixed ViT checkpoint not found: $VIT_FIXED" >&2; exit 1; }
  [[ -d "${FLAN_T5_XL_SNAPSHOT:-}" ]] || { echo "[FATAL] flan-t5-xl snapshot not found. Set HF_HOME or FLAN_T5_XL_SNAPSHOT." >&2; exit 1; }
}

_jsonl_benchmark_done() {
  local tag="$1"
  local bench="$2"
  python - "$OUT_JSONL" "$tag" "$bench" <<'PY'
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

_okvqa_done() {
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

_prune_t5() {
  local calib="$1"
  local text_json="$2"
  local jid="sparsegpt_split_${calib}_text_t5only_${JOB_STAMP}_seed${SEED}"
  local ckpt="$REPO_ROOT/pruned_checkpoint/${jid}.pth"

  if [[ "$RUN_PRUNE_T5" == "1" && ! ( "$SKIP_EXISTING_T5" == "1" && -f "$ckpt" ) ]]; then
    echo ""
    echo "############################################################"
    echo "## prune T5-only | SparseGPT | text calibration=${calib}"
    echo "############################################################"
    python evaluate_blip.py \
      --cfg-path "$CFG_T5_BASE" \
      --options "model.pretrained=${BLIP2_PRETRAINED}" \
      --prune_calib_mode t5_c4_text \
      --importance_scope llm_only \
      --c4_calib_json "$text_json" \
      --no_prune_vit \
      --pruning_method blipt5_sparsegpt_pruner \
      --t5_prune_spec "$T5_SPEC" \
      --score_method "$SCORE_METHOD" \
      --max_sparsity_per_layer "$MAX_SPARSITY_PER_LAYER" \
      --num_data "$NUM_DATA" \
      --num_data_first_stage "$NUM_DATA_FIRST_STAGE" \
      --prunining_dataset_batch_size "$PRUNING_CALIB_BATCH" \
      --job_id "$jid" \
      --save_pruned_model
  else
    echo "[INFO] reuse T5 checkpoint: $ckpt"
  fi

  [[ -f "$ckpt" ]] || { echo "[FATAL] T5 checkpoint not found after pruning/reuse: $ckpt" >&2; exit 1; }
  T5_CKPT_OUT="$ckpt"
}

_merge_and_eval() {
  local calib="$1"
  local t5_ckpt="$2"
  local t5_stem
  local vit_stem
  local merged
  local eval_port
  local eval_tag
  local okvqa_job
  local skip_mmbench=0
  local skip_mmmu=0
  local skip_okvqa=0
  local skip_mathvista=0
  t5_stem="$(basename "$t5_ckpt" .pth)"
  vit_stem="$(basename "$VIT_FIXED" .pth)"
  merged="$OUT_DIR/merged_${t5_stem}__vit_${vit_stem}.pth"
  eval_port=$((MASTER_PORT_BASE + EVAL_RUN_INDEX))
  EVAL_RUN_INDEX=$((EVAL_RUN_INDEX + 1))
  eval_tag="sparsegpt_${calib}_text_t5_fixed_okvqa_vit_${JOB_STAMP}_seed${SEED}"
  okvqa_job="okvqa_eval_sparsegpt_${calib}_text_t5_fixed_okvqa_vit_${JOB_STAMP}_seed${SEED}"

  if [[ "$RESUME_SKIP_DONE_EVALS" == "1" ]]; then
    _jsonl_benchmark_done "$eval_tag" "MMBench" && skip_mmbench=1
    _jsonl_benchmark_done "$eval_tag" "MMMU" && skip_mmmu=1
    _jsonl_benchmark_done "$eval_tag" "MathVista_full_holdout" && skip_mathvista=1
    _okvqa_done "$okvqa_job" && skip_okvqa=1
  fi

  if [[ "$RUN_EVAL" == "1" && -f "$merged" && "$skip_mmbench" == "1" && "$skip_mmmu" == "1" && "$skip_okvqa" == "1" && "$skip_mathvista" == "1" ]]; then
    echo "[INFO] all evals already done for $eval_tag; skip merge/eval"
    return 0
  fi

  echo ""
  echo "############################################################"
  echo "## merge + four evals | SparseGPT text=${calib} | fixed OKVQA ViT"
  echo "## resume skips: MMBench=$skip_mmbench MMMU=$skip_mmmu OKVQA=$skip_okvqa MathVista=$skip_mathvista"
  echo "############################################################"
  CKPT_T5_ONLY="$t5_ckpt" \
  CKPT_VIT_ONLY="$VIT_FIXED" \
  MERGED_CKPT="$merged" \
  RUN_MERGE=1 \
  RUN_EVAL="$RUN_EVAL" \
  EVAL_BATCH_SIZE="$EVAL_BATCH_SIZE" \
  MASTER_PORT="$eval_port" \
  LAVIS_METRICS_JSONL="$OUT_JSONL" \
  LAVIS_EVAL_CALIB_TAG="sparsegpt_${calib}_text_t5_fixed_okvqa_vit_${JOB_STAMP}_seed${SEED}" \
  EVAL_JOB_OKVQA="$okvqa_job" \
  SKIP_MMBENCH="$skip_mmbench" \
  SKIP_MMMU="$skip_mmmu" \
  SKIP_OKVQA="$skip_okvqa" \
  SKIP_MATHVISTA="$skip_mathvista" \
    bash "$SCRIPT_DIR/run_ecoflap_split_merge_eval_fourbench.sh"
}

_preflight_global

if [[ "$APPEND_METRICS" != "1" ]]; then
  : > "$OUT_JSONL"
fi

echo "[INFO] repo root:      $REPO_ROOT"
echo "[INFO] GPU:            CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "[INFO] method:         SparseGPT"
echo "[INFO] calibration:    $CALIBS"
echo "[INFO] fixed ViT:      $VIT_FIXED"
echo "[INFO] merged out dir: $OUT_DIR"
echo "[INFO] metrics jsonl:  $OUT_JSONL"

read -r -a _calibs <<< "$CALIBS"
EVAL_RUN_INDEX=0
for calib in "${_calibs[@]}"; do
  raw_json="$(_raw_json_for_calib "$calib")"
  text_json="$SPLIT_DATA_DIR/sparsegpt_${calib}_${JOB_STAMP}_seed${SEED}_text_only.json"
  manifest_json="$SPLIT_DATA_DIR/sparsegpt_${calib}_${JOB_STAMP}_seed${SEED}_manifest.json"
  _write_text_only_json "$raw_json" "$text_json" "$manifest_json" "$calib"
  T5_CKPT_OUT=""
  _prune_t5 "$calib" "$text_json"
  t5_ckpt="$T5_CKPT_OUT"
  _merge_and_eval "$calib" "$t5_ckpt"
done

echo ""
echo "########## DONE: SparseGPT four text T5 + fixed OKVQA ViT ##########"
echo "  merged checkpoints: $OUT_DIR"
echo "  metrics jsonl:      $OUT_JSONL"
