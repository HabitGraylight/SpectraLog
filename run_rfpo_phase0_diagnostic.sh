#!/bin/bash
# RFPO Phase 0: diagnostic only. Collect graph/frontier/curvature metrics without changing reward.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WANDB_MODE=${WANDB_MODE:-online}
export OUTPUT_DIR=${OUTPUT_DIR:-"$SCRIPT_DIR/outputs/rfpo_phase0_diagnostic"}

exec bash "$SCRIPT_DIR/run_rfpo_training.sh" \
  trainer.experiment_name=rfpo_phase0_diagnostic \
  data.train_max_samples=${TRAIN_MAX_SAMPLES:-512} \
  data.val_max_samples=${VAL_MAX_SAMPLES:-128} \
  trainer.total_epochs=${TOTAL_EPOCHS:-1} \
  trainer.test_freq=${TEST_FREQ:-10} \
  reward.rfpo.diagnostic_only=true \
  reward.rfpo.min_success_bank_size=${MIN_SUCCESS_BANK_SIZE:-32} \
  "$@"
