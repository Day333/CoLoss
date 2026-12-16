#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATASET=Solar
GPU_ID=${GPU_ID:-0}
NUM_PAIRS=${NUM_PAIRS:-4096}
LOSS_CONFIGS=(
  "96 16 0.6"
  "192 16 0.6"
  "336 16 0.6"
  "720 16 0.6"
)

LEARNING_RATE_720=0.001
BATCH_SIZE_720=32
NUM_PAIRS_720=4096

source "${SCRIPT_DIR}/_run_dataset.sh"
