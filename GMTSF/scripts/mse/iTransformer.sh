#!/usr/bin/env bash
set -euo pipefail
gmtsf_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
model="iTransformer"
datasets=("$@")
if (( ${#datasets[@]} == 0 )); then
  datasets=(LBNL BTS_A BTS_B BTS_C Mortar_bldg40 Mortar_bldg6 Mortar_bldg8)
fi
read -r -a horizons <<< "${PRED_LENS:-96 192 336 720}"
for dataset in "${datasets[@]}"; do
  for horizon in "${horizons[@]}"; do
    gpu_args=()
    if [[ -n "${GPU:-}" ]]; then gpu_args=(--gpu "${GPU}"); fi
    "${PYTHON:-python}" -u "${gmtsf_root}/run.py" --model "${model}" --dataset "${dataset}" \
      --pred_len "${horizon}" --seed "${SEED:-2026}" "${gpu_args[@]}"
  done
done
