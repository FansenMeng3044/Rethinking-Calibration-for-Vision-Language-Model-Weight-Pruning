#!/usr/bin/env bash
set -Eeuo pipefail

export QWEN_MATRIX_ATV_REPO="${QWEN_MATRIX_ATV_REPO:-/private/workspace/hycui/project/ATV-Pruning}"
export QWEN_MATRIX_TAMP_PROJECT_DIR="${QWEN_MATRIX_TAMP_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
export QWEN_MATRIX_LMMS_EVAL_SOURCE_DIR="${QWEN_MATRIX_LMMS_EVAL_SOURCE_DIR:-/private/workspace/hycui/project/lmms-eval-official}"
export QWEN_MATRIX_PYTHON="${QWEN_MATRIX_PYTHON:-/private/workspace/hycui/envs/qwen2vl/bin/python}"
export QWEN_MATRIX_BASE_MODEL_PATH="${QWEN_MATRIX_BASE_MODEL_PATH:-/private/workspace/hycui/model/Qwen2-VL-7B-Instruct}"
export QWEN_MATRIX_IMAGE_ROOT="${QWEN_MATRIX_IMAGE_ROOT:-/private/workspace/hycui/mfs}"

export QWEN_MATRIX_CUDA_DEVICE=6
export QWEN_MATRIX_EVAL_CUDA_DEVICE=6
export QWEN_MATRIX_SPARSITY="${QWEN_MATRIX_SPARSITY:-0.5}"
export QWEN_MATRIX_SPARSITY_TYPE="${QWEN_MATRIX_SPARSITY_TYPE:-unstructured}"
export QWEN_MATRIX_ALPHA="${QWEN_MATRIX_ALPHA:-1}"
export QWEN_MATRIX_NSAMPLES="${QWEN_MATRIX_NSAMPLES:-128}"
export QWEN_MATRIX_SEED="${QWEN_MATRIX_SEED:-42}"
export QWEN_MATRIX_MODEL="${QWEN_MATRIX_MODEL:-qwen2-vl-7b}"
export QWEN_MATRIX_EVALS="${QWEN_MATRIX_EVALS:-mmbench okvqa mmmu mathvista}"
export QWEN_MATRIX_RUN_PRUNE="${QWEN_MATRIX_RUN_PRUNE:-1}"
export QWEN_MATRIX_RUN_EVAL="${QWEN_MATRIX_RUN_EVAL:-1}"
export QWEN_MATRIX_OVERWRITE="${QWEN_MATRIX_OVERWRITE:-0}"
export QWEN_MATRIX_EVAL_MIN_FREE_MIB="${QWEN_MATRIX_EVAL_MIN_FREE_MIB:-24000}"

export QWEN_TAMP_OUTPUT_ROOT="${QWEN_TAMP_OUTPUT_ROOT:-/private/workspace/hycui/model/qwen2vl7b_tamp_pruned}"
export QWEN_TAMP_RESULT_ROOT="${QWEN_TAMP_RESULT_ROOT:-/private/workspace/hycui/project/Tamp/results/qwen2vl7b_tamp_fourcalib}"

exec bash "${QWEN_MATRIX_ATV_REPO}/qwen/run_qwen2vl7b_fourcalib_common.sh" tamp
