#!/usr/bin/env bash
set -euo pipefail

repo_dir="${QWEN_SIM_REPO:-/private/workspace/hycui/project/ATV-Pruning}"
python_bin="${QWEN_SIM_PYTHON:-/private/workspace/hycui/envs/qwen2vl/bin/python}"
gpu="${QWEN_SIM_GPU:-0}"
samples="${QWEN_SIM_SAMPLES:-32}"
output_dir="${QWEN_SIM_OUTPUT_DIR:-/private/workspace/hycui/mfs/qwen2vl7b_tamp_mmmu_layer_activation_similarity}"

export CUDA_VISIBLE_DEVICES="${gpu}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "${repo_dir}"
exec "${python_bin}" -u qwen/visualize_layer_activation_similarity.py \
  --data_json /private/workspace/hycui/mfs/calibration_sharegpt4v/mmmu_calibration_sharegpt4v.json \
  --image_root /private/workspace/hycui/mfs \
  --dense_model /private/workspace/hycui/model/Qwen2-VL-7B-Instruct \
  --ckpt joint=/private/workspace/hycui/model/qwen2vl7b_tamp_pruned/qwen2-vl-7b_tamp_mmmu_s0p5_unstructured_seed42 \
  --ckpt separate=/private/workspace/hycui/model/qwen2vl7b_tamp_textonly_pruned/qwen2-vl-7b_tamp_textonly_mmmu_s0p5_unstructured_seed42 \
  --out_dir "${output_dir}" \
  --max_samples "${samples}" \
  --seed 42 \
  --precision bf16 \
  --attn_implementation sdpa
