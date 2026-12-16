#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATASET=ETTh2
GPU_ID=${GPU_ID:-0}
NUM_PAIRS=${NUM_PAIRS:-4096}
LOSS_CONFIGS=(
  "96 3 0.7"
  "192 6 1.0"
  "336 6 1.0"
  "720 3 0.7"
)

source "${SCRIPT_DIR}/_run_dataset.sh"
