#!/usr/bin/env bash
set -euo pipefail
model=$1
dataset=$2
shift 2
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
run_root=${IMTSF_RUN_ROOT:-$project_root/runs/imtsf}
python_bin=${PYTHON_BIN:-python}
loss=${LOSS_NAME:-mse}
case "$loss" in mse|dbloss|coloss|dbloss_coloss|fredf) ;; *) echo "Unsupported loss: $loss" >&2; exit 2 ;; esac
device=${DEVICE:-cuda:0}
seed=${SEED:-2026}
case "$dataset" in
  P12|HumanActivity|USHCN|Seabirds) profile=${DATA_PROFILE:-apn} ;;
  *) echo "Unsupported dataset: $dataset" >&2; exit 2 ;;
esac
if [[ "$profile" == apn ]]; then
  data_root=${IMTSF_DATA_ROOT:-$project_root/dataset/imtsf-apn}
  run_root="$run_root/apn-aligned"
elif [[ "$profile" == project ]]; then
  data_root=${IMTSF_DATA_ROOT:-$project_root/dataset/imtsf}
else
  echo "Unsupported DATA_PROFILE: $profile" >&2; exit 2
fi
destination="$run_root/$model/$dataset"
if [[ "$loss" != mse ]]; then destination="$run_root/$loss/$model/$dataset"; fi
loss_args=(--loss "$loss")
if [[ "$loss" == dbloss || "$loss" == dbloss_coloss ]]; then
  loss_args+=(--db-tau-init "${DB_TAU_INIT:-0.2}")
fi
if [[ "$loss" == dbloss_coloss ]]; then
  loss_args+=(--cv-aux-weight "${CV_AUX_WEIGHT:-0.1}"
    --loss-patch-len "${LOSS_PATCH_LEN:-full}" --num-pairs "${NUM_PAIRS:-4096}")
  if [[ -n "${CV_TIME_UNIT:-}" ]]; then loss_args+=(--cv-time-unit "$CV_TIME_UNIT"); fi
elif [[ "$loss" == coloss ]]; then
  loss_args+=(--cv-weight-mode "${CV_WEIGHT_MODE:-adaptive}"
    --cv-alpha-init "${CV_ALPHA_INIT:-${CV_ALPHA:-0.4}}" --cv-beta-init "${CV_BETA_INIT:-${CV_BETA:-0.6}}"
    --loss-patch-len "${LOSS_PATCH_LEN:-12}" --num-pairs "${NUM_PAIRS:-4096}")
fi
if [[ -n "${LOSS_TIME_UNIT:-}" ]]; then loss_args+=(--loss-time-unit "$LOSS_TIME_UNIT"); fi
training_args=()
if [[ -n "${BATCH_SIZE:-}" ]]; then training_args+=(--batch-size "$BATCH_SIZE"); fi
if [[ -n "${LEARNING_RATE:-}" ]]; then training_args+=(--learning-rate "$LEARNING_RATE"); fi
if [[ -n "${EPOCHS:-}" ]]; then training_args+=(--epochs "$EPOCHS"); fi
if [[ -n "${PATIENCE:-}" ]]; then training_args+=(--patience "$PATIENCE"); fi
cd "$project_root"
exec "$python_bin" -m IMTSF.run train --model "$model" --dataset "$dataset" \
  --data "$data_root/$dataset/data.npz" \
  --output "$destination/seed${seed}-$(date +%Y%m%d-%H%M%S)-$$" \
  --data-profile "$profile" --device "$device" --seed "$seed" \
  "${training_args[@]}" "${loss_args[@]}" "$@"
