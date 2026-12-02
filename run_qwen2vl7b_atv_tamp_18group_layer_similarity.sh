#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  printf 'Usage: %s ANALYSIS_SOURCE PHYSICAL_GPU\n' "$0" >&2
  printf 'ANALYSIS_SOURCE: mmbench | mmmu | okvqa\n' >&2
  exit 2
fi

analysis_source="$1"
physical_gpu="$2"
case "${analysis_source}" in
  mmbench|mmmu|okvqa) ;;
  *)
    printf 'Unsupported analysis source: %s\n' "${analysis_source}" >&2
    exit 2
    ;;
esac
if [[ ! "${physical_gpu}" =~ ^[0-9]+$ ]]; then
  printf 'PHYSICAL_GPU must be an integer, got %s\n' "${physical_gpu}" >&2
  exit 2
fi

repo_dir="${QWEN_MATRIX_REPO:-/private/workspace/hycui/project/ATV-Pruning}"
python_bin="${QWEN_MATRIX_PYTHON:-/private/workspace/hycui/envs/qwen2vl/bin/python}"
image_root="${QWEN_MATRIX_IMAGE_ROOT:-/private/workspace/hycui/mfs}"
model_root="${QWEN_MATRIX_MODEL_ROOT:-/private/workspace/hycui/model}"
output_root="${QWEN_MATRIX_OUTPUT_ROOT:-/private/workspace/hycui/mfs/qwen2vl7b_atv_tamp_18group_layer_similarity}"
max_samples="${QWEN_MATRIX_SAMPLES:-32}"

dense_model="${model_root}/Qwen2-VL-7B-Instruct"
data_json="${image_root}/calibration_sharegpt4v/${analysis_source}_calibration_sharegpt4v.json"

export CUDA_VISIBLE_DEVICES="${physical_gpu}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

is_complete() {
  local target="$1"
  [[ -s "${target}/summary.json" ]] &&
    [[ -s "${target}/selected_samples.json" ]] &&
    [[ -s "${target}/per_layer_similarity_to_dense.csv" ]] &&
    [[ -s "${target}/per_layer_similarity_rel_l2.png" ]] &&
    [[ -s "${target}/per_layer_similarity_cosine.png" ]]
}

validate_group() {
  local target="$1"
  "${python_bin}" - "${target}" <<'PY'
import csv
import json
import math
import os
import sys

root = sys.argv[1]
with open(os.path.join(root, "summary.json"), encoding="utf-8") as handle:
    summary = json.load(handle)
with open(os.path.join(root, "selected_samples.json"), encoding="utf-8") as handle:
    samples = json.load(handle)
with open(
    os.path.join(root, "per_layer_similarity_to_dense.csv"), encoding="utf-8"
) as handle:
    rows = list(csv.DictReader(handle))

assert summary["num_samples"] == 32, summary["num_samples"]
assert summary["num_language_layers"] == 28, summary["num_language_layers"]
assert len(samples) == 32, len(samples)
assert len(rows) == 168, len(rows)
assert {row["model"] for row in rows} == {"joint", "separate"}
assert {row["token_group"] for row in rows} == {"visual", "prompt", "answer"}
for model in ("joint", "separate"):
    for group in ("visual", "prompt", "answer"):
        selected = [
            row
            for row in rows
            if row["model"] == model and row["token_group"] == group
        ]
        assert sorted(int(row["block"]) for row in selected) == list(range(28))
for row in rows:
    for key, value in row.items():
        if key.endswith("_mean") or key.endswith("_median"):
            assert math.isfinite(float(value)), (key, value)
for filename in (
    "per_layer_similarity_rel_l2.png",
    "per_layer_similarity_cosine.png",
):
    assert os.path.getsize(os.path.join(root, filename)) > 10000
print("group_validation_ok", root)
PY
}

checkpoint_paths() {
  local method="$1"
  local calibration="$2"
  if [[ "${method}" == atv ]]; then
    joint_path="${model_root}/qwen2vl7b_atv_pruned/qwen2-vl-7b_atv_${calibration}_a1_s0p5_unstructured_seed42"
    separate_path="${model_root}/qwen2vl7b_atv_textonly_pruned/qwen2-vl-7b_atv_textonly_${calibration}_s0p5_unstructured_seed42"
  else
    joint_path="${model_root}/qwen2vl7b_tamp_pruned/qwen2-vl-7b_tamp_${calibration}_s0p5_unstructured_seed42"
    separate_path="${model_root}/qwen2vl7b_tamp_textonly_pruned/qwen2-vl-7b_tamp_textonly_${calibration}_s0p5_unstructured_seed42"
  fi
}

test -x "${python_bin}"
test -d "${repo_dir}"
test -d "${dense_model}"
test -s "${data_json}"
mkdir -p "${output_root}/logs"

cd "${repo_dir}"
for method in atv tamp; do
  for calibration in mmbench mmmu okvqa; do
    checkpoint_paths "${method}" "${calibration}"
    test -d "${joint_path}"
    test -d "${separate_path}"

    target="${output_root}/${method}/calibration_${calibration}/analysis_${analysis_source}"
    group_log="${output_root}/logs/${method}_${calibration}_on_${analysis_source}.log"
    mkdir -p "${target}"

    if is_complete "${target}"; then
      validate_group "${target}"
      printf '[SKIP complete] method=%s calibration=%s analysis=%s\n' \
        "${method}" "${calibration}" "${analysis_source}"
      continue
    fi

    printf '[START] method=%s calibration=%s analysis=%s gpu=%s\n' \
      "${method}" "${calibration}" "${analysis_source}" "${physical_gpu}"
    "${python_bin}" -u qwen/visualize_layer_activation_similarity.py \
      --data_json "${data_json}" \
      --image_root "${image_root}" \
      --dense_model "${dense_model}" \
      --ckpt "joint=${joint_path}" \
      --ckpt "separate=${separate_path}" \
      --out_dir "${target}" \
      --max_samples "${max_samples}" \
      --seed 42 \
      --precision bf16 \
      --attn_implementation sdpa \
      >"${group_log}" 2>&1
    validate_group "${target}"
    printf '[DONE] method=%s calibration=%s analysis=%s\n' \
      "${method}" "${calibration}" "${analysis_source}"
  done
done

printf '[SOURCE COMPLETE] analysis=%s gpu=%s\n' "${analysis_source}" "${physical_gpu}"
