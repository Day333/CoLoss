#!/usr/bin/env bash
set -euo pipefail
dataset=${1:?Usage: run_model.sh DATASET [options]}
case "$dataset" in
  P12) selected_alpha=0.6; selected_beta=0.4; selected_patch=full; selected_batch=64; selected_lr=0.0005 ;;
  HumanActivity) selected_alpha=0.95; selected_beta=0.05; selected_patch=full; selected_batch=32; selected_lr=0.001 ;;
  USHCN) selected_alpha=0.8; selected_beta=0.2; selected_patch=full; selected_batch=32; selected_lr=0.001 ;;
  Seabirds) selected_alpha=0.4; selected_beta=0.6; selected_patch=full; selected_batch=32; selected_lr=0.001 ;;
  *) echo "Unsupported dataset: $dataset" >&2; exit 2 ;;
esac
export LOSS_NAME=coloss
export CV_WEIGHT_MODE="${CV_WEIGHT_MODE:-fixed}"
export CV_ALPHA="${CV_ALPHA:-$selected_alpha}"
export CV_BETA="${CV_BETA:-$selected_beta}"
export LOSS_PATCH_LEN="${LOSS_PATCH_LEN:-$selected_patch}"
export BATCH_SIZE="${BATCH_SIZE:-$selected_batch}"
export LEARNING_RATE="${LEARNING_RATE:-$selected_lr}"
export NUM_PAIRS="${NUM_PAIRS:-4096}"
export SEED="${SEED:-2026}"
export EPOCHS="${EPOCHS:-300}"
export PATIENCE="${PATIENCE:-5}"
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/../../_run.sh" Hi-Patch "$@"
