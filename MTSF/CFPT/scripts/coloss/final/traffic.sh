#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATASET=Traffic
GPU_ID=${GPU_ID:-0}
NUM_PAIRS=${NUM_PAIRS:-4096}
LOSS_CONFIGS=(
  "96 16 0.6"
  "192 16 0.6"
  "336 16 0.6"
  "720 16 0.6"
)

source "${SCRIPT_DIR}/_run_dataset.sh"
