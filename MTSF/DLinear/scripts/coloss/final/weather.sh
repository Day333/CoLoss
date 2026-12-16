#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATASET=Weather
GPU_ID=${GPU_ID:-0}
NUM_PAIRS=${NUM_PAIRS:-4096}
LOSS_CONFIGS=(
  "96 6 0.5"
  "192 6 0.5"
  "336 3 0.7"
  "720 6 0.5"
)

LEARNING_RATE_336=0.0001
BATCH_SIZE_336=32
NUM_PAIRS_336=max

source "${SCRIPT_DIR}/_run_dataset.sh"
