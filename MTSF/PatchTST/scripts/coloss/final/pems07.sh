#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATASET=PEMS07
GPU_ID=${GPU_ID:-0}
NUM_PAIRS=${NUM_PAIRS:-4096}
LEARNING_RATE=0.0001
LEARNING_RATE_12=0.0005
LEARNING_RATE_24=0.0005
LEARNING_RATE_48=0.0005
LOSS_CONFIGS=(
  "12 1 0.1"
  "24 2 0.1"
  "48 4 0.1"
)

source "${SCRIPT_DIR}/_run_dataset.sh"
