#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="${SPARSEGPT_MATRIX_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"

export WANDA_MATRIX_ALGORITHM=sparsegpt
export WANDA_MATRIX_PROJECT_DIR="${project_dir}"
export WANDA_MATRIX_CUDA_DEVICE="${SPARSEGPT_MATRIX_CUDA_DEVICE:-3}"
export WANDA_MATRIX_NSAMPLES="${SPARSEGPT_MATRIX_NSAMPLES:-128}"
export WANDA_MATRIX_SOURCES="${SPARSEGPT_MATRIX_SOURCES:-mathvista mmbench mmmu okvqa}"
export WANDA_MATRIX_EVALS="${SPARSEGPT_MATRIX_EVALS:-mmbench okvqa mmmu mathvista}"
export WANDA_MATRIX_SKIP_COMPLETED="${SPARSEGPT_MATRIX_SKIP_COMPLETED:-1}"
export WANDA_MATRIX_RECOVER_INCOMPLETE="${SPARSEGPT_MATRIX_RECOVER_INCOMPLETE:-1}"
export WANDA_MATRIX_PRUNE_MIN_FREE_MIB="${SPARSEGPT_MATRIX_PRUNE_MIN_FREE_MIB:-38000}"
export WANDA_MATRIX_EVAL_MIN_FREE_MIB="${SPARSEGPT_MATRIX_EVAL_MIN_FREE_MIB:-24000}"

for name in \
  PYTHON MODEL_PATH CALIB_DIR IMAGE_ROOT SEED RUN_PRUNE RUN_EVAL DRY_RUN \
  EVAL_LIMIT RESULTS_DIR LOG_DIR EVAL_ROOT STATUS_DIR; do
  sparsegpt_name="SPARSEGPT_MATRIX_${name}"
  wanda_name="WANDA_MATRIX_${name}"
  if [[ -n "${!sparsegpt_name:-}" ]]; then
    printf -v "${wanda_name}" '%s' "${!sparsegpt_name}"
    export "${wanda_name}"
  fi
done

exec bash \
  "${project_dir}/scripts/prune/wanda_joint_both50_fourcalib_eval.sh" \
  "${1:-all}"
