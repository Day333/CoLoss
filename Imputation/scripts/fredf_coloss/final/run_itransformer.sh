#!/usr/bin/env bash
set -euo pipefail
export MODEL_NAME=iTransformer LOSS_NAME=fredf_coloss
FUSION_CONFIGS=(
  "BeijingAir 0.125 0.8 0.1 12 0.001 16"
  "BeijingAir 0.25 0.8 0.8 12 0.001 16"
  "BeijingAir 0.375 0.5 0.02 12 0.001 16"
  "BeijingAir 0.5 0.5 0.02 12 0.001 16"
  "ItalyAir 0.125 0.8 0.1 12 0.001 16"
  "ItalyAir 0.25 0.8 0.1 12 0.001 16"
  "ItalyAir 0.375 0.8 0.1 12 0.001 16"
  "ItalyAir 0.5 0.8 0.1 12 0.001 16"
  "PhysioNet2012 0.125 0.8 0.1 16 0.001 16"
  "PhysioNet2012 0.25 0.8 0.1 16 0.001 16"
  "PhysioNet2012 0.375 0.8 0.1 16 0.001 16"
  "PhysioNet2012 0.5 0.8 0.1 16 0.001 16"
  "ETTh1 0.125 0.8 0.1 16 0.001 16"
  "ETTh1 0.25 0.8 0.2 16 0.001 16"
  "ETTh1 0.375 0.8 0.8 16 0.001 16"
  "ETTh1 0.5 0.8 0.8 16 0.001 16"
  "ECL 0.125 0.8 0.1 96 0.001 16"
  "ECL 0.25 0.8 0.1 96 0.001 16"
  "ECL 0.375 0.8 0.1 96 0.001 16"
  "ECL 0.5 0.8 0.1 96 0.001 16"
)
source "$(dirname -- "${BASH_SOURCE[0]}")/_run_selected.sh" --dropout "${DROPOUT:-0.1}" "$@"
