#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATASET=ETTm1
GPU_ID=${GPU_ID:-0}
NUM_PAIRS=${NUM_PAIRS:-4096}
LOSS_CONFIGS=(
  "96 6 0.9"
  "192 3 0.8"
  "336 6 0.8"
  "720 3 0.5"
)

source "${SCRIPT_DIR}/_run_dataset.sh"
