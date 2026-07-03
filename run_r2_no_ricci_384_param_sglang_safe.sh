#!/bin/bash
# Parameterized R2 no-Ricci 384-step experiment.
set -euo pipefail
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$SCRIPT_DIR/.pydeps/hfhub_only:$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"

RUN_TAG=${RUN_TAG:-"r2_no_ricci_384_seed123_beta008_2n1e"}
SEED=${SEED:-123}
BETA_POSITIVE=${BETA_POSITIVE:-0.08}
NUM_NORMAL=${NUM_NORMAL:-2}
NUM_EXPLORE=${NUM_EXPLORE:-1}
ROLLOUT_N=${ROLLOUT_N:-$((NUM_NORMAL + NUM_EXPLORE))}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-3}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.35}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-5}
export WANDB_PROJECT=${WANDB_PROJECT:-"r2_grpo_qwen3_0.6b_gsm8k"}
export WANDB_MODE=${WANDB_MODE:-online}

SFT_MODEL_PATH=${SFT_MODEL_PATH:-"/root/workspace/ft/qwen3-0.6b-cold-start-sft"}
TRAIN_DATA=${TRAIN_DATA:-"/root/data/gsm8k/train.parquet"}
TEST_DATA=${TEST_DATA:-"/root/data/gsm8k/test.parquet"}
OUTPUT_DIR=${OUTPUT_DIR:-"$SCRIPT_DIR/outputs/$RUN_TAG"}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-"$RUN_TAG"}

mkdir -p "$OUTPUT_DIR" "$OUTPUT_DIR/response_logs"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    trainer.val_before_train=False \
    data.train_files="$TRAIN_DATA" \
    data.val_files="$TEST_DATA" \
    data.train_batch_size=4 \
    data.train_max_samples=512 \
    data.val_max_samples=128 \
    data.seed="$SEED" \
    data.max_prompt_length=512 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.shuffle=False \
    actor_rollout_ref.model.path="$SFT_MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=2 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization="$GPU_MEMORY_UTILIZATION" \
    actor_rollout_ref.rollout.max_model_len=2048 \
    actor_rollout_ref.rollout.max_num_seqs=4 \
    actor_rollout_ref.rollout.max_num_batched_tokens=512 \
    actor_rollout_ref.rollout.enforce_eager=true \
    actor_rollout_ref.rollout.n="$ROLLOUT_N" \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.calculate_log_probs=false \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.agent.num_workers=1 \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_overlap_schedule=true \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.enable_memory_saver=false \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_radix_cache=true \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_chunked_prefix_cache=true \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="$WANDB_PROJECT" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=64 \
    trainer.test_freq=64 \
    trainer.total_epochs="$TOTAL_EPOCHS" \
    trainer.default_local_dir="$OUTPUT_DIR" \
    trainer.resume_mode=disable \
    reward.num_workers=1 \
    actor_rollout_ref.actor.spectral_lambda=0.0 \
    actor_rollout_ref.actor.spectral_dynamic_lambda=false \
    reward.manifold_health.enable=false \
    reward.manifold_health.alpha=0.0 \
    reward.rfpo.enable=false \
    reward.rfpo.diagnostic_only=true \
    reward.rfpo.beta=0.0 \
    reward.rfpo.lambda_invalid=0.0 \
    reward.rfpo.max_steps=12 \
    reward.rfpo.min_step_tokens=4 \
    reward.rfpo.min_success_bank_size=32 \
    reward.rfpo.recent_bank_sample=128 \
    reward.rfpo.curvature_bank_size=4096 \
    reward.r2_grpo.enable=true \
    reward.r2_grpo.mode=advantage_modulation \
    reward.r2_grpo.beta_positive="$BETA_POSITIVE" \
    reward.r2_grpo.weight_min=0.0 \
    reward.r2_grpo.weight_max=1.10 \
    reward.r2_grpo.warmup_steps=0 \
    reward.r2_grpo.use_negative_invalid_weight=false \
    reward.r2_grpo.compute_ricci=false \
    reward.r2_grpo.quality_gate=true \
    reward.r2_grpo.quality_min_delta=-0.001 \
    reward.r2_grpo.quality_min_score=1.0 \
    reward.r2_grpo.suppress_bad_explore=true \
    reward.r2_grpo.bad_explore_weight=0.0 \
    reward.r2_grpo.require_ricci_valid=false \
    reward.r2_grpo.ricci_valid_fallback=1.0 \
    reward.r2_grpo.adaptive_ricci_enable=false \
    reward.r2_grpo.adaptive_start_step=96 \
    reward.r2_grpo.adaptive_ramp_steps=128 \
    reward.r2_grpo.adaptive_success_threshold=0.35 \
    reward.r2_grpo.adaptive_success_ramp=0.20 \
    reward.r2_grpo.adaptive_final_fallback=1.0 \
    reward.explorer.enable=true \
    reward.explorer.type=r2_extra_high_temp \
    reward.explorer.num_normal_per_prompt="$NUM_NORMAL" \
    reward.explorer.num_explore_per_prompt="$NUM_EXPLORE" \
    reward.explorer.temperature=1.05 \
    reward.explorer.top_p=1.0 \
    reward.explorer.use_behavior_logprob_as_old_logprob=true \
    reward.response_logging.enable=true \
    reward.response_logging.path="$OUTPUT_DIR/response_logs/responses_${RUN_TAG}.jsonl" \
    reward.response_logging.max_records=512 \
    "$@"
