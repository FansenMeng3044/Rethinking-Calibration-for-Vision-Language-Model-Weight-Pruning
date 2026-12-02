#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="${WANDA_MATRIX_PROJECT_DIR:-/private/workspace/hycui/project/Tamp}"
status_dir="${WANDA_MATRIX_STATUS_DIR:-${project_dir}/results/wanda_joint_both50_controller}"
pipeline="${project_dir}/scripts/prune/wanda_joint_both50_fourcalib_eval.sh"
pid_file="${status_dir}/pipeline.pid"

mkdir -p "${status_dir}"

if [[ -s "${pid_file}" ]]; then
  old_pid="$(tr -d '[:space:]' < "${pid_file}")"
  if [[ "${old_pid}" =~ ^[0-9]+$ ]] && kill -0 "${old_pid}" 2>/dev/null; then
    echo "Pure-Wanda 4x4 pipeline is already running (PID ${old_pid})."
    exit 0
  fi
fi

if [[ -s "${status_dir}/state.json" ]] &&
   grep -Eq '"phase"[[:space:]]*:[[:space:]]*"complete"' \
     "${status_dir}/state.json"; then
  echo "Pure-Wanda 4x4 pipeline is already complete."
  exit 0
fi

timestamp="$(date +%Y%m%d_%H%M%S)"
launcher_log="${status_dir}/pipeline_${timestamp}.log"
cd "${project_dir}"
nohup env \
  WANDA_MATRIX_CUDA_DEVICE=1 \
  WANDA_MATRIX_SKIP_COMPLETED=1 \
  WANDA_MATRIX_RECOVER_INCOMPLETE=1 \
  bash "${pipeline}" all > "${launcher_log}" 2>&1 &
pipeline_pid=$!
printf '%s\n' "${pipeline_pid}" > "${pid_file}"
printf '%s\n' "${launcher_log}" > "${status_dir}/latest_log"
echo "Started Pure-Wanda 4x4 pipeline on physical GPU1."
echo "PID: ${pipeline_pid}"
echo "Log: ${launcher_log}"
