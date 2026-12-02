#!/usr/bin/env bash
set -Eeuo pipefail

if (( $# > 2 )); then
  echo "Usage: bash run_tamp_mmbench.sh [SPARSITY_RATIO] [SPARSITY_TYPE]" >&2
  exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
runner="${script_dir}/run_tamp_calibrations.sh"

if [[ ! -f "${runner}" ]]; then
  echo "error: shared TAMP runner not found: ${runner}" >&2
  exit 2
fi

sparsity_ratio="${1:-0.5}"
sparsity_type="${2:-unstructured}"

exec bash "${runner}" "${sparsity_ratio}" "${sparsity_type}" mmbench
