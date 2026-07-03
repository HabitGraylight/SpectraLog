#!/bin/bash
# R2 novelty-guided exploration + late continuous Ricci guard.
# Encourages low-policy-probability successful exploration, while Ricci/length
# filters suppress failed off-manifold or overlong exploration after warmup.
set -euo pipefail
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-5}
export WANDB_PROJECT=${WANDB_PROJECT:-"r2_grpo_qwen3_0.6b_gsm8k"}
export WANDB_MODE=${WANDB_MODE:-online}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

RUN_TAG=${RUN_TAG:-"r2_novelty_ricci_late_guard_384_seed123"}
OUTPUT_DIR=${OUTPUT_DIR:-"$SCRIPT_DIR/outputs/$RUN_TAG"}

RUN_TAG="$RUN_TAG" \
SEED=123 \
BETA_POSITIVE=0.08 \
NUM_NORMAL=2 \
NUM_EXPLORE=1 \
OUTPUT_DIR="$OUTPUT_DIR" \
EXPERIMENT_NAME="$RUN_TAG" \
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.25} \
    "$SCRIPT_DIR/run_r2_no_ricci_384_param_sglang_safe.sh" \
    reward.r2_grpo.compute_ricci=true \
    reward.r2_grpo.require_ricci_valid=false \
    reward.r2_grpo.ricci_valid_fallback=1.0 \
    reward.r2_grpo.weight_min=1.0 \
    reward.r2_grpo.weight_max=1.22 \
    reward.r2_grpo.suppress_bad_explore=false \
    reward.r2_grpo.penalize_bad_offmanifold=false \
    reward.r2_grpo.contrastive_ricci_enable=true \
    reward.r2_grpo.contrastive_start_step=128 \
    reward.r2_grpo.contrastive_continuous_frontier=true \
    reward.r2_grpo.contrastive_frontier_bonus=0.03 \
    reward.r2_grpo.contrastive_frontier_min=0.35 \
    reward.r2_grpo.contrastive_off_lambda=0.14 \
    reward.r2_grpo.contrastive_invalid_min=0.30 \
    reward.r2_grpo.contrastive_score_max=0.0 \
    reward.r2_grpo.contrastive_delta_max=-0.000001 \
    reward.r2_grpo.contrastive_length_guard=true \
    reward.r2_grpo.contrastive_clip_ratio=0.92 \
    reward.r2_grpo.contrastive_length_penalty=0.06 \
    reward.r2_grpo.novelty_bonus_enable=true \
    reward.r2_grpo.novelty_min_gap=0.001 \
    reward.r2_grpo.novelty_bonus=2.0 \
    reward.r2_grpo.novelty_ricci_min=0.25 \
    reward.explorer.type=novelty_gap_controlled \
    reward.explorer.temperature=1.12 \
    reward.explorer.top_p=0.98 \
    reward.explorer.ricci_scheduler_enable=false \
    "$@"
