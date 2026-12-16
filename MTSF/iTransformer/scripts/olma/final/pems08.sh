#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATASET=PEMS08
export OLMA_WEIGHTS_12=${OLMA_WEIGHTS_12:-0.50,0.25,0.25}
export OLMA_WEIGHTS_24=${OLMA_WEIGHTS_24:-0.25,0.25,0.50}
export OLMA_WEIGHTS_48=${OLMA_WEIGHTS_48:-0.50,0.25,0.25}
exec bash "${SCRIPT_DIR}/_run_dataset.sh"
