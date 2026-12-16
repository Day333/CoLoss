#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATASET=PEMS04
GPU_ID=${GPU_ID:-0}
NUM_PAIRS=${NUM_PAIRS:-4096}
LOSS_CONFIGS=(
  "12 12 0.6"
  "24 12 0.6"
  "48 12 0.6"
)

source "${SCRIPT_DIR}/_run_dataset.sh"
