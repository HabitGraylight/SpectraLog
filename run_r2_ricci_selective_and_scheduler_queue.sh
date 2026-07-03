#!/bin/bash
# Queue the two Ricci experiments that avoid directly gating good explore samples.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

GPU_ID=${GPU_ID:-5}
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export WANDB_PROJECT=${WANDB_PROJECT:-"r2_grpo_qwen3_0.6b_gsm8k"}
export WANDB_MODE=${WANDB_MODE:-online}

run_one() {
    local run_tag="$1"
    shift
    local output_dir="$SCRIPT_DIR/outputs/$run_tag"

    mkdir -p "$output_dir"
    echo "[$(date -Is)] START $run_tag on GPU $GPU_ID"
    RUN_TAG="$run_tag" \
    SEED=123 \
    BETA_POSITIVE=0.08 \
    NUM_NORMAL=2 \
    NUM_EXPLORE=1 \
    OUTPUT_DIR="$output_dir" \
    EXPERIMENT_NAME="$run_tag" \
        "$SCRIPT_DIR/run_r2_no_ricci_384_param_sglang_safe.sh" \
        reward.r2_grpo.compute_ricci=true \
        reward.r2_grpo.require_ricci_valid=false \
        reward.r2_grpo.ricci_valid_fallback=1.0 \
        "$@" \
        2>&1 | tee "$output_dir/train.log"
    echo "[$(date -Is)] DONE $run_tag"
}

run_one r2_ricci_bad_off_penalty_384_seed123 \
    reward.r2_grpo.penalize_bad_offmanifold=true \
    reward.r2_grpo.bad_offmanifold_weight=0.0 \
    reward.r2_grpo.bad_offmanifold_score_max=0.0 \
    reward.r2_grpo.bad_offmanifold_invalid_min=0.35 \
    reward.r2_grpo.suppress_bad_explore=false \
    reward.explorer.ricci_scheduler_enable=false

run_one r2_ricci_policy_scheduler_384_seed123 \
    reward.r2_grpo.penalize_bad_offmanifold=false \
    reward.r2_grpo.suppress_bad_explore=true \
    reward.explorer.ricci_scheduler_enable=true \
    reward.explorer.scheduler_ema=0.75 \
    reward.explorer.frontier_low=0.25 \
    reward.explorer.off_high=0.35 \
    reward.explorer.core_high=0.55 \
    reward.explorer.temperature_step=0.08 \
    reward.explorer.min_temperature=0.90 \
    reward.explorer.max_temperature=1.20 \
    reward.explorer.top_p_step=0.03 \
    reward.explorer.min_top_p=0.95 \
    reward.explorer.max_top_p=1.0 \
    reward.explorer.increase_explore_on_core=true \
    reward.explorer.max_num_explore_per_prompt=2

