#!/usr/bin/env bash
set -Eeuo pipefail

common="${QWEN_MATRIX_COMMON:-/private/workspace/hycui/project/ATV-Pruning/qwen/run_qwen2vl7b_fourcalib_common.sh}"
exec bash "${common}" tamp
