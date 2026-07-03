#!/bin/bash
# Queue the next R2 no-Ricci experiments on one GPU.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

GPU_ID=${GPU_ID:-5}
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export WANDB_PROJECT=${WANDB_PROJECT:-"r2_grpo_qwen3_0.6b_gsm8k"}
export WANDB_MODE=${WANDB_MODE:-online}

run_one() {
    local run_tag="$1"
    local seed="$2"
    local beta="$3"
    local num_normal="$4"
    local num_explore="$5"
    local output_dir="$SCRIPT_DIR/outputs/$run_tag"

    mkdir -p "$output_dir"
    echo "[$(date -Is)] START $run_tag on GPU $GPU_ID"
    RUN_TAG="$run_tag" \
    SEED="$seed" \
    BETA_POSITIVE="$beta" \
    NUM_NORMAL="$num_normal" \
    NUM_EXPLORE="$num_explore" \
    OUTPUT_DIR="$output_dir" \
    EXPERIMENT_NAME="$run_tag" \
        "$SCRIPT_DIR/run_r2_no_ricci_384_param_sglang_safe.sh" \
        2>&1 | tee "$output_dir/train.log"
    echo "[$(date -Is)] DONE $run_tag"
}

run_one r2_no_ricci_384_seed42_beta008_2n1e 42 0.08 2 1
run_one r2_no_ricci_384_seed456_beta008_2n1e 456 0.08 2 1
run_one r2_no_ricci_384_seed123_beta004_2n1e 123 0.04 2 1
run_one r2_no_ricci_384_seed123_beta012_2n1e 123 0.12 2 1
run_one r2_no_ricci_384_seed123_beta008_1n2e 123 0.08 1 2

