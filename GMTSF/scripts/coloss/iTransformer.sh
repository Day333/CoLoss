#!/usr/bin/env bash
set -euo pipefail
gmtsf_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
datasets=("$@")
if (( ${#datasets[@]} == 0 )); then
  datasets=(LBNL BTS_A BTS_B BTS_C Mortar_bldg40 Mortar_bldg6 Mortar_bldg8)
fi
read -r -a horizons <<< "${PRED_LENS:-96 192 336 720}"
for dataset in "${datasets[@]}"; do
  for horizon in "${horizons[@]}"; do
    mse_weight=0.4
    graph_weight=0.6
    cv_patch_count=1
    case "${dataset}:${horizon}" in
      LBNL:96) mse_weight=0.7; graph_weight=0.3 ;;
      LBNL:192) mse_weight=0.8; graph_weight=0.2 ;;
      BTS_A:96) mse_weight=0.7; graph_weight=0.3 ;;
      BTS_A:192) mse_weight=0.7; graph_weight=0.3; cv_patch_count=4 ;;
      BTS_A:720) mse_weight=0.7; graph_weight=0.3 ;;
      Mortar_bldg6:96) mse_weight=0.95; graph_weight=0.05 ;;
      Mortar_bldg6:192) mse_weight=0.9; graph_weight=0.1 ;;
      Mortar_bldg6:336) mse_weight=0.9; graph_weight=0.1 ;;
      Mortar_bldg6:720) mse_weight=0.8; graph_weight=0.2 ;;
      Mortar_bldg8:192) mse_weight=0.9; graph_weight=0.1 ;;
    esac
    gpu_args=()
    if [[ -n "${GPU:-}" ]]; then gpu_args=(--gpu "${GPU}"); fi
    "${PYTHON:-python}" -u "${gmtsf_root}/run.py" --model "iTransformer" --dataset "${dataset}" \
      --loss CoLoss --pred_len "${horizon}" --seed "${SEED:-2026}" \
      --cv_num_patches "${CV_NUM_PATCHES:-${cv_patch_count}}" --alpha_add_loss "${CV_MSE_WEIGHT:-${mse_weight}}" \
      --beta_add_loss "${CV_AUX_WEIGHT:-${graph_weight}}" "${gpu_args[@]}"
  done
done
