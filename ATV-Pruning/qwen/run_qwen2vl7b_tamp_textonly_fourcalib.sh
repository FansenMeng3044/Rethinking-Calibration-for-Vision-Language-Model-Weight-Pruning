#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QWEN_MATRIX_CALIBRATION_MODALITY="${QWEN_MATRIX_CALIBRATION_MODALITY:-text}" \
  bash "${script_dir}/run_qwen2vl7b_fourcalib_common.sh" tamp
