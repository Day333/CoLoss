#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATASET=ECL
GPU_ID=${GPU_ID:-0}
NUM_PAIRS=${NUM_PAIRS:-4096}
LOSS_CONFIGS=(
  "96 6 0.5"
  "192 3 0.5"
  "336 3 0.5"
  "720 6 0.9"
)

source "${SCRIPT_DIR}/_run_dataset.sh"
