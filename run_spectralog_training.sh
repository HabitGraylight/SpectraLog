#!/bin/bash
# SpectraLog 训练启动脚本（基于原 GRPO 配置）
set -euo pipefail
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"

# 配置
export CUDA_VISIBLE_DEVICES=6
export WANDB_PROJECT="spectralog_qwen3_0.6b_gsm8k"


SFT_MODEL_PATH="/root/workspace/ft/qwen3-0.6b-cold-start-sft"
TRAIN_DATA="/root/data/gsm8k/train.parquet"
TEST_DATA="/root/data/gsm8k/test.parquet"
OUTPUT_DIR="/root/workspace/verl/output/spectralog_qwen3_0.6b_gsm8k"

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 启动 SpectraLog 增强的 GRPO 训练
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    trainer.val_before_train=False \
    data.train_files=$TRAIN_DATA \
    data.val_files=$TEST_DATA \
    data.train_batch_size=8 \
    data.max_prompt_length=512 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.shuffle=False \
    actor_rollout_ref.model.path=$SFT_MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='spectralog_qwen3_0.6b_gsm8k' \
    trainer.experiment_name='spectralog_v1' \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=1000 \
    trainer.test_freq=10 \
    trainer.total_epochs=4 \
    trainer.default_local_dir=$OUTPUT_DIR \
    actor_rollout_ref.actor.spectral_dynamic_lambda=true \
    actor_rollout_ref.actor.spectral_dynamic_eta=0.1 \
    actor_rollout_ref.actor.spectral_dynamic_eps=1e-8 \
    actor_rollout_ref.actor.spectral_lambda=0.0 \
    reward.manifold_health.enable=true \
    reward.manifold_health.alpha=0.1 \
    reward.response_logging.enable=true \
    reward.response_logging.path=$OUTPUT_DIR/response_logs/responses_rank_eff.jsonl \
    reward.response_logging.max_records=0 \
    $@

# SpectraLog 核心参数说明:
# - spectral_lambda=1e-4: 谱正则化系数（Policy Loss 增加平滑项）
# - manifold_health.enable=true: 启用流形健康奖励
# - manifold_health.alpha=0.1: 对数增益系数（师兄推荐 0.05-0.2）
