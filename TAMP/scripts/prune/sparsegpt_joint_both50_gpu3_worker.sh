#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="${SPARSEGPT_MATRIX_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
status_dir="${SPARSEGPT_MATRIX_STATUS_DIR:-${project_dir}/results/sparsegpt_joint_both50_controller}"
pipeline="${project_dir}/scripts/prune/sparsegpt_joint_both50_fourcalib_eval.sh"
cuda_device="${SPARSEGPT_MATRIX_CUDA_DEVICE:-3}"
minimum_free_mib="${SPARSEGPT_MATRIX_PRUNE_MIN_FREE_MIB:-38000}"
stable_checks_required="${SPARSEGPT_MATRIX_GPU_STABLE_CHECKS:-3}"

mkdir -p "${status_dir}"

write_wait_state() {
  local free_mib="$1"
  local stable_checks="$2"
  local temporary="${status_dir}/state.json.tmp.$$"
  printf '{\n' > "${temporary}"
  printf '  "updated_at": "%s",\n' "$(date --iso-8601=seconds)" >> "${temporary}"
  printf '  "phase": "waiting_for_gpu",\n' >> "${temporary}"
  printf '  "source": "",\n' >> "${temporary}"
  printf '  "benchmark": "",\n' >> "${temporary}"
  printf '  "completed_models": 0,\n' >> "${temporary}"
  printf '  "total_models": 4,\n' >> "${temporary}"
  printf '  "completed_evals": 0,\n' >> "${temporary}"
  printf '  "total_evals": 16,\n' >> "${temporary}"
  printf '  "message": "GPU %s has %s MiB free; stable checks %s/%s (need %s MiB)"\n' \
    "${cuda_device}" "${free_mib}" "${stable_checks}" \
    "${stable_checks_required}" "${minimum_free_mib}" >> "${temporary}"
  printf '}\n' >> "${temporary}"
  mv -- "${temporary}" "${status_dir}/state.json"
}

stable_checks=0
while true; do
  free_mib="$(
    nvidia-smi --id="${cuda_device}" --query-gpu=memory.free \
      --format=csv,noheader,nounits | head -n 1 | tr -d ' '
  )"
  if [[ "${free_mib}" =~ ^[0-9]+$ ]] &&
     ((free_mib >= minimum_free_mib)); then
    stable_checks=$((stable_checks + 1))
    if ((stable_checks >= stable_checks_required)); then
      break
    fi
  else
    stable_checks=0
  fi
  write_wait_state "${free_mib:-unknown}" "${stable_checks}"
  sleep 60
done

echo "GPU ${cuda_device} is ready with ${free_mib} MiB free."
exec env \
  SPARSEGPT_MATRIX_CUDA_DEVICE="${cuda_device}" \
  SPARSEGPT_MATRIX_SKIP_COMPLETED=1 \
  SPARSEGPT_MATRIX_RECOVER_INCOMPLETE=1 \
  bash "${pipeline}" all
