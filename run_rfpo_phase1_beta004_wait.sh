#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/outputs/rfpo_phase1_beta004_waited}"
mkdir -p "$OUTPUT_DIR"
WAIT_LOG="$OUTPUT_DIR/wait.log"
echo "[$(date -Is)] Waiting for a GPU with memory.used < ${MAX_GPU_MEM_USED:-8000} MiB and util < ${MAX_GPU_UTIL:-20}%" | tee -a "$WAIT_LOG"
while true; do
  GPU=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, -v max_mem="${MAX_GPU_MEM_USED:-8000}" -v max_util="${MAX_GPU_UTIL:-20}" '{gsub(/ /,"",$1); gsub(/ /,"",$2); gsub(/ /,"",$3); if (gpu == "" && ($2 + 0) < (max_mem + 0) && ($3 + 0) < (max_util + 0)) gpu=$1} END {print gpu}')
  if [[ -n "${GPU}" ]]; then
    echo "[$(date -Is)] Selected GPU ${GPU}" | tee -a "$WAIT_LOG"
    break
  fi
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | tee -a "$WAIT_LOG"
  sleep "${GPU_WAIT_SECONDS:-60}"
done
export CUDA_VISIBLE_DEVICES="$GPU"
export OUTPUT_DIR
export MIN_SUCCESS_BANK_SIZE=${MIN_SUCCESS_BANK_SIZE:-128}
export MIN_CURVATURE_BANK_SIZE=${MIN_CURVATURE_BANK_SIZE:-32}
export RFPO_BETA=${RFPO_BETA:-0.04}
export RFPO_LAMBDA_INVALID=${RFPO_LAMBDA_INVALID:-0.01}
export RFPO_GROUP_UNCERTAINTY_FLOOR=${RFPO_GROUP_UNCERTAINTY_FLOOR:-0.0}
exec bash "$SCRIPT_DIR/run_rfpo_phase1_reward.sh"   trainer.experiment_name=rfpo_phase1_beta004_waited   trainer.default_local_dir="$OUTPUT_DIR"   "$@"
