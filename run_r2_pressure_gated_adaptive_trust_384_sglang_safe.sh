#!/bin/bash
# RRE Pressure-Gated Adaptive Trust Region: state-based Ricci with constraint backoff.
# Geometry strength grows with reliability but backs off under off-manifold/curvature pressure.
set -euo pipefail
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
export WANDB_PROJECT=${WANDB_PROJECT:-"r2_grpo_qwen3_0.6b_gsm8k"}
export WANDB_MODE=${WANDB_MODE:-online}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

RUN_TAG=${RUN_TAG:-"r2_pressure_gated_adaptive_trust_384_seed123"}
OUTPUT_DIR=${OUTPUT_DIR:-"$SCRIPT_DIR/outputs/$RUN_TAG"}

RUN_TAG="$RUN_TAG" \
SEED=123 \
BETA_POSITIVE=0.00 \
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
    reward.r2_grpo.weight_max=1.0 \
    reward.r2_grpo.suppress_bad_explore=false \
    reward.r2_grpo.penalize_bad_offmanifold=false \
    reward.r2_grpo.contrastive_ricci_enable=false \
    reward.r2_grpo.novelty_bonus_enable=false \
    reward.r2_grpo.frontier_expansion_enable=true \
    reward.r2_grpo.frontier_expansion_alpha=0.0 \
    reward.r2_grpo.frontier_expansion_start_step=0 \
    reward.r2_grpo.frontier_expansion_ramp_steps=1 \
    reward.r2_grpo.frontier_expansion_max_abs=1.0 \
    reward.r2_grpo.frontier_expansion_center_by_group=true \
    reward.r2_grpo.frontier_expansion_normalize=false \
    reward.r2_grpo.frontier_expansion_apply_to_all=true \
    reward.r2_grpo.frontier_expansion_explore_scale=1.10 \
    reward.r2_grpo.frontier_trust_region_enable=true \
    reward.r2_grpo.frontier_trust_use_trust_advantage=true \
    reward.r2_grpo.frontier_trust_min_progress=0.02 \
    reward.r2_grpo.frontier_trust_progress_penalty=0.22 \
    reward.r2_grpo.frontier_trust_length_penalty=0.18 \
    reward.r2_grpo.frontier_trust_off_drift_penalty=0.30 \
    reward.r2_grpo.frontier_trust_curvature_penalty=0.18 \
    reward.r2_grpo.adaptive_trust_enable=true \
    reward.r2_grpo.adaptive_trust_ema_beta=0.92 \
    reward.r2_grpo.adaptive_trust_alpha_min=0.06 \
    reward.r2_grpo.adaptive_trust_alpha_max=0.26 \
    reward.r2_grpo.adaptive_trust_success_mid=0.20 \
    reward.r2_grpo.adaptive_trust_success_width=0.18 \
    reward.r2_grpo.adaptive_trust_gate_mid=0.55 \
    reward.r2_grpo.adaptive_trust_gate_width=0.25 \
    reward.r2_grpo.adaptive_trust_progress_mid=0.10 \
    reward.r2_grpo.adaptive_trust_progress_width=0.18 \
    reward.r2_grpo.adaptive_trust_target_length_clip=0.28 \
    reward.r2_grpo.adaptive_trust_target_off_drift=0.12 \
    reward.r2_grpo.adaptive_trust_target_curvature=0.16 \
    reward.r2_grpo.adaptive_trust_pressure_width=0.20 \
    reward.r2_grpo.adaptive_trust_max_pressure=1.20 \
    reward.r2_grpo.adaptive_trust_pressure_gate_enable=true \
    reward.r2_grpo.adaptive_trust_pressure_gate_strength=0.78 \
    reward.r2_grpo.adaptive_trust_pressure_gate_floor=0.42 \
    reward.r2_grpo.adaptive_trust_len_pressure_weight=0.20 \
    reward.r2_grpo.adaptive_trust_off_pressure_weight=0.35 \
    reward.r2_grpo.adaptive_trust_curv_pressure_weight=0.45 \
    reward.rfpo.min_success_bank_size=32 \
    reward.rfpo.min_curvature_bank_size=16 \
    reward.rfpo.local_bank_sample=384 \
    reward.rfpo.recent_bank_sample=192 \
    reward.rfpo.curvature_bank_size=4096 \
    reward.explorer.type=frontier_expansion \
    reward.explorer.temperature=1.14 \
    reward.explorer.top_p=0.98 \
    reward.explorer.ricci_scheduler_enable=false \
    "$@"
