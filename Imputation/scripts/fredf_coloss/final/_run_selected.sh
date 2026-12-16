#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
read -r -a datasets <<< "${DATASETS:-BeijingAir ItalyAir PhysioNet2012 ETTh1 ECL}"
read -r -a mask_rates <<< "${MASK_RATES:-0.125 0.25 0.375 0.5}"
for dataset in "${datasets[@]}"; do
  for mask_rate in "${mask_rates[@]}"; do
    case "$mask_rate" in
      .125|0.125|0.1250) mask_rate=0.125 ;;
      .25|0.25|0.250|0.2500) mask_rate=0.25 ;;
      .375|0.375|0.3750) mask_rate=0.375 ;;
      .5|0.5|0.50|0.500|0.5000) mask_rate=0.5 ;;
      *) echo "Unsupported mask rate: $mask_rate" >&2; exit 2 ;;
    esac
    selected_frequency=""
    for config in "${FUSION_CONFIGS[@]}"; do
      read -r config_dataset config_mask frequency aux patch lr batch <<< "$config"
      if [[ "$config_dataset" == "$dataset" && "$config_mask" == "$mask_rate" ]]; then
        selected_frequency=$frequency
        selected_aux=$aux
        selected_patch=$patch
        selected_lr=$lr
        selected_batch=$batch
        break
      fi
    done
    if [[ -z "$selected_frequency" ]]; then
      echo "No FreDF+CoLoss configuration: $MODEL_NAME/$dataset/$mask_rate" >&2
      exit 2
    fi
    DATASETS="$dataset" MASK_RATES="$mask_rate"       FREQUENCY_WEIGHT="${FREQUENCY_WEIGHT:-$selected_frequency}"       CV_AUX_WEIGHT="${CV_AUX_WEIGHT:-$selected_aux}"       CV_ALPHA="${CV_ALPHA:-0.4}" CV_BETA="${CV_BETA:-0.6}"       LOSS_PATCH_LEN="${LOSS_PATCH_LEN:-$selected_patch}"       LEARNING_RATE="${LEARNING_RATE:-$selected_lr}" BATCH_SIZE="${BATCH_SIZE:-$selected_batch}"       bash "$SCRIPT_DIR/../../_run_benchmark.sh"         --device "${DEVICE:-cuda}" --lr-schedule "${LR_SCHEDULE:-type1}"         --num-workers "${NUM_WORKERS:-0}" "$@"
  done
done
