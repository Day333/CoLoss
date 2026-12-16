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
    selected_alpha=""
    for config in "${CV_CONFIGS[@]}"; do
      read -r config_dataset config_mask alpha beta patch lr batch <<< "$config"
      if [[ "$config_dataset" == "$dataset" && "$config_mask" == "$mask_rate" ]]; then
        selected_alpha=$alpha
        selected_beta=$beta
        selected_patch=$patch
        selected_lr=$lr
        selected_batch=$batch
        break
      fi
    done
    if [[ -z "$selected_alpha" ]]; then
      echo "No CoLoss configuration: $MODEL_NAME/$dataset/$mask_rate" >&2
      exit 2
    fi
    if [[ "$selected_alpha" == pending ]]; then
      echo "CoLoss configuration pending: $MODEL_NAME/$dataset/$mask_rate; skipping" >&2
      continue
    fi
    DATASETS="$dataset" MASK_RATES="$mask_rate"       CV_ALPHA="${CV_ALPHA:-$selected_alpha}" CV_BETA="${CV_BETA:-$selected_beta}"       LOSS_PATCH_LEN="${LOSS_PATCH_LEN:-$selected_patch}"       LEARNING_RATE="${LEARNING_RATE:-$selected_lr}" BATCH_SIZE="${BATCH_SIZE:-$selected_batch}"       bash "$SCRIPT_DIR/../../_run_benchmark.sh" --device "${DEVICE:-cuda}" "$@"
  done
done
