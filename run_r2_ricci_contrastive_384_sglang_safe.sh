#!/bin/bash
# R2 + contrastive Ricci: reinforce successful frontier exploration and amplify
# negative advantages for failed off-manifold exploration.
set -euo pipefail
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-5}
export WANDB_PROJECT=${WANDB_PROJECT:-"r2_grpo_qwen3_0.6b_gsm8k"}
export WANDB_MODE=${WANDB_MODE:-online}

RUN_TAG=${RUN_TAG:-"r2_ricci_contrastive_384_seed123"}
OUTPUT_DIR=${OUTPUT_DIR:-"$SCRIPT_DIR/outputs/$RUN_TAG"}

RUN_TAG="$RUN_TAG" \
SEED=123 \
BETA_POSITIVE=0.08 \
NUM_NORMAL=2 \
NUM_EXPLORE=1 \
OUTPUT_DIR="$OUTPUT_DIR" \
EXPERIMENT_NAME="$RUN_TAG" \
    "$SCRIPT_DIR/run_r2_no_ricci_384_param_sglang_safe.sh" \
    reward.r2_grpo.compute_ricci=true \
    reward.r2_grpo.require_ricci_valid=false \
    reward.r2_grpo.ricci_valid_fallback=1.0 \
    reward.r2_grpo.weight_min=1.0 \
    reward.r2_grpo.weight_max=1.25 \
    reward.r2_grpo.suppress_bad_explore=false \
    reward.r2_grpo.penalize_bad_offmanifold=false \
    reward.r2_grpo.contrastive_ricci_enable=true \
    reward.r2_grpo.contrastive_frontier_bonus=0.04 \
    reward.r2_grpo.contrastive_frontier_min=0.45 \
    reward.r2_grpo.contrastive_off_lambda=0.20 \
    reward.r2_grpo.contrastive_invalid_min=0.35 \
    reward.r2_grpo.contrastive_score_max=0.0 \
    reward.r2_grpo.contrastive_delta_max=-0.000001 \
    reward.explorer.ricci_scheduler_enable=false \
    "$@"
