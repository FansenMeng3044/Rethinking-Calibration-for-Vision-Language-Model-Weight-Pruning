#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="${ATV_TEXT_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
exec bash \
  "${project_dir}/scripts/prune/atv_textonly_fourcalib_llava_next_8b_prune.sh" \
  "$@"
