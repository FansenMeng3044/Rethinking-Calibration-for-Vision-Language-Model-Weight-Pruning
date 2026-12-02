#!/usr/bin/env bash
set -Eeuo pipefail

repo_dir="/private/workspace/hycui/project/ATV-Pruning"
python_bin="/private/workspace/hycui/envs/qwen2vl/bin/python"
base_model="/private/workspace/hycui/model/Qwen2-VL-7B-Instruct"
download_runtime="/private/workspace/hycui/mfs/atv_official_calibration_runtime"
download_root="/private/workspace/hycui/mfs/LLaVA-NeXT-Data"
archive_dir="${download_root}/llava_next_raw_format"
runtime="/private/workspace/hycui/mfs/qwen_atv_official_sharegpt4v_experiment"
raw_json="${runtime}/llava_next_raw_format_processed.json"
task_split="${runtime}/task_split.json"
manifest="${runtime}/official_sharegpt4v_seed21_n128_manifest.json"
image_root="${archive_dir}"
launcher_status="${runtime}/launcher.status"

mkdir -p "${runtime}"

set_status() {
  printf '%s %s\n' "$(date -Is)" "$1" >"${launcher_status}.tmp"
  mv "${launcher_status}.tmp" "${launcher_status}"
}

on_error() {
  local code=$?
  set_status "FAILED exit=${code} line=${BASH_LINENO[0]}"
  exit "${code}"
}
trap on_error ERR

set_status "WAIT_FOR_OFFICIAL_HF_SNAPSHOT"
download_pid=$(cat "${download_runtime}/download.pid")
while kill -0 "${download_pid}" 2>/dev/null; do
  sleep 30
done
if ! grep -q 'LLaVA-NeXT-Data' "${download_runtime}/download.log"; then
  echo "Official dataset snapshot did not report a completed output path" >&2
  exit 5
fi
archive_count=$(find "${archive_dir}" -maxdepth 1 -type f \
  -name 'llava_next_raw_format_images_*.tar.gz' | wc -l)
if [[ "${archive_count}" -ne 11 ]]; then
  echo "Expected 11 official image archives; found ${archive_count}" >&2
  exit 5
fi

set_status "MATERIALIZE_OFFICIAL_SHAREGPT4V_CALIBRATION"
"${python_bin}" "${repo_dir}/qwen/prepare_official_sharegpt4v_calibration.py" \
  --raw-json "${raw_json}" \
  --image-root "${image_root}" \
  --archive-dir "${archive_dir}" \
  --task-split-out "${task_split}" \
  --manifest-out "${manifest}" \
  --seed 21 \
  --nsamples 128 \
  >"${runtime}/prepare_calibration.log" 2>&1

set_status "SMOKE_ALL_128_OFFICIAL_ROWS"
(
  cd "${repo_dir}"
  export PYTHONPATH="${repo_dir}${PYTHONPATH:+:${PYTHONPATH}}"
  "${python_bin}" "${repo_dir}/qwen/smoke_official_sharegpt4v_calibration.py" \
    --model-path "${base_model}" \
    --data-path "${raw_json}" \
    --task-split-path "${task_split}" \
    --image-folder "${image_root}" \
    --summary-out "${runtime}/official_sharegpt4v_loader_smoke.json"
) >"${runtime}/loader_smoke.log" 2>&1

free_gpus=()
while [[ "${#free_gpus[@]}" -lt 2 ]]; do
  free_gpus=()
  while IFS=, read -r index memory utilization; do
    index=${index//[[:space:]]/}
    memory=${memory//[[:space:]]/}
    utilization=${utilization//[[:space:]]/}
    if (( memory < 1000 && utilization < 10 )); then
      free_gpus+=("${index}")
    fi
  done < <(
    nvidia-smi \
      --query-gpu=index,memory.used,utilization.gpu \
      --format=csv,noheader,nounits
  )
  if [[ "${#free_gpus[@]}" -lt 2 ]]; then
    set_status "WAIT_FOR_TWO_IDLE_GPUS"
    sleep 60
  fi
done

baseline_gpu="${free_gpus[0]}"
frozen_gpu="${free_gpus[1]}"
printf '%s\n' \
  "baseline_gpu=${baseline_gpu}" \
  "frozen_gpu=${frozen_gpu}" \
  >"${runtime}/gpu_assignment.txt"

set_status "LAUNCH_PIPELINES baseline_gpu=${baseline_gpu} frozen_gpu=${frozen_gpu}"
nohup env ATV_OFFICIAL_BASELINE_GPU="${baseline_gpu}" \
  bash "${repo_dir}/qwen/run_official_qwen2vl7b_atv_sharegpt4v_baseline_nine_eval.sh" \
  >"${runtime}/baseline.log" 2>&1 &
echo $! >"${runtime}/baseline.pid"

nohup env ATV_FROZEN_GPU="${frozen_gpu}" \
  bash "${repo_dir}/qwen/run_official_qwen2vl7b_atv_sameimage_frozen_nine_eval.sh" \
  >"${runtime}/frozen.log" 2>&1 &
echo $! >"${runtime}/frozen.pid"

set_status "PIPELINES_RUNNING baseline_pid=$(cat "${runtime}/baseline.pid") frozen_pid=$(cat "${runtime}/frozen.pid")"
trap - ERR
echo "Launched official ATV baseline and frozen-selection extension."
