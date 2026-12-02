#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="${TAMP_MATRIX_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
exec bash \
  "${project_dir}/scripts/prune/tamp_fourcalib_prune_eval_common.sh" \
  separate "$@"
