#!/usr/bin/env bash
set -euo pipefail

# This runner intentionally preserves ATV's official task list and delegates
# all task prompting, generation configuration, post-processing, and metrics
# to the pinned lmms-eval v0.4 checkout.
LMMS_EVAL_REPO="${LMMS_EVAL_REPO:-/private/workspace/hycui/project/lmms-eval-atv-v0.4}"
PYTHON_BIN="${PYTHON_BIN:-/private/workspace/hycui/envs/qwen2vl/bin/python}"
MODEL_PATH="${MODEL_PATH:-/private/workspace/hycui/model/Qwen2-VL-7B-Instruct}"
OUTPUT_PATH="${OUTPUT_PATH:-/private/workspace/hycui/project/ATV-Pruning/results/Qwen2-VL-7B-official-v04}"
RUN_NAME="${RUN_NAME:-Qwen2-VL-7B}"
CACHE_ROOT="${CACHE_ROOT:-/private/workspace/hycui/mfs/atv_official_eval_v04}"
PUBLIC_ENTRYPOINT="${PUBLIC_ENTRYPOINT:-/private/workspace/hycui/mfs/atv_official_eval_v04/lmms_eval_v04_public_entrypoint.py}"
TASKS="${TASKS:-ok_vqa_val2014,vizwiz_vqa_val,textvqa_val,gqa,pope,scienceqa_img,mmbench_en_dev,mme,mmmu_val}"

export PYTHONPATH="${LMMS_EVAL_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${CACHE_ROOT}/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export HF_HUB_CACHE="${HUGGINGFACE_HUB_CACHE}"
# v0.4 initializes an OpenAI client while importing MMMU utilities, although
# the official mmmu_val metric does not call that client.  A non-secret
# placeholder satisfies import-time validation without enabling API requests.
export OPENAI_API_KEY="${OPENAI_API_KEY:-unused-local-init}"

mkdir -p "${OUTPUT_PATH}"

cd "${LMMS_EVAL_REPO}"
exec "${PYTHON_BIN}" "${PUBLIC_ENTRYPOINT}" \
    --model qwen2_vl \
    --model_args "pretrained=${MODEL_PATH}" \
    --tasks "${TASKS}" \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix "${RUN_NAME}" \
    --output_path "${OUTPUT_PATH}" \
    "$@"
