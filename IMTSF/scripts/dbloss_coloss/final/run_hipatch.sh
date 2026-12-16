#!/usr/bin/env bash
set -euo pipefail
dataset=${1:?Usage: run_model.sh DATASET [options]}
case "$dataset" in
  P12) selected_weight=0.2; selected_batch=64; selected_lr=0.0005 ;;
  HumanActivity) selected_weight=0.8; selected_batch=32; selected_lr=0.001 ;;
  USHCN) selected_weight=0.4; selected_batch=32; selected_lr=0.0001 ;;
  Seabirds) selected_weight=0.2; selected_batch=32; selected_lr=0.001 ;;
  *) echo "Unsupported dataset: $dataset" >&2; exit 2 ;;
esac
export LOSS_NAME=dbloss_coloss
export CV_AUX_WEIGHT="${CV_AUX_WEIGHT:-$selected_weight}"
export BATCH_SIZE="${BATCH_SIZE:-$selected_batch}"
export LEARNING_RATE="${LEARNING_RATE:-$selected_lr}"
export LOSS_PATCH_LEN="${LOSS_PATCH_LEN:-full}"
export NUM_PAIRS="${NUM_PAIRS:-4096}"
export DB_TAU_INIT="${DB_TAU_INIT:-0.2}"
export SEED="${SEED:-2026}"
export EPOCHS="${EPOCHS:-300}"
export PATIENCE="${PATIENCE:-5}"
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/../../_run.sh" Hi-Patch "$@"
