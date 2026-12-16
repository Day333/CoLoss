#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATASET=ETTh2
GPU_ID=${GPU_ID:-0}
NUM_PAIRS=${NUM_PAIRS:-4096}
LOSS_CONFIGS=(
  "96 3 0.9"
  "192 6 1.0"
  "336 6 0.9"
  "720 6 1.0"
)

source "${SCRIPT_DIR}/_run_dataset.sh"
