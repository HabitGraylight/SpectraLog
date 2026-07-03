#!/bin/bash
# RFPO Phase 1: reward only. Use after Phase 0 shows nonzero frontier/curvature signal.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WANDB_MODE=${WANDB_MODE:-online}
export OUTPUT_DIR=${OUTPUT_DIR:-"$SCRIPT_DIR/outputs/rfpo_phase1_reward"}

exec bash "$SCRIPT_DIR/run_rfpo_training.sh" \
  trainer.experiment_name=rfpo_phase1_reward \
  data.train_max_samples=${TRAIN_MAX_SAMPLES:-512} \
  data.val_max_samples=${VAL_MAX_SAMPLES:-128} \
  trainer.total_epochs=${TOTAL_EPOCHS:-1} \
  trainer.test_freq=${TEST_FREQ:-10} \
  reward.rfpo.diagnostic_only=false \
  reward.rfpo.min_success_bank_size=${MIN_SUCCESS_BANK_SIZE:-128} \
  reward.rfpo.min_curvature_bank_size=${MIN_CURVATURE_BANK_SIZE:-32} \
  reward.rfpo.beta=${RFPO_BETA:-0.05} \
  reward.rfpo.lambda_invalid=${RFPO_LAMBDA_INVALID:-0.05} \
  reward.rfpo.group_uncertainty_floor=${RFPO_GROUP_UNCERTAINTY_FLOOR:-0.0} \
  "$@"
