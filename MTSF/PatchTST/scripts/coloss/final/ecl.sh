#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATASET=ECL
GPU_ID=${GPU_ID:-0}
NUM_PAIRS=${NUM_PAIRS:-4096}
LOSS_CONFIGS=(
  "96 6 0.5"
  "192 6 0.5"
  "336 6 0.5"
  "720 6 0.5"
)

LEARNING_RATE_96=0.001

NUM_PAIRS_96=max

LEARNING_RATE_192=0.0005

NUM_PAIRS_192=max

source "${SCRIPT_DIR}/_run_dataset.sh"
