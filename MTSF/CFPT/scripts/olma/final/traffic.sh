#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATASET=Traffic
export OLMA_WEIGHTS_96=${OLMA_WEIGHTS_96:-0.25,0.50,0.25}
export OLMA_WEIGHTS_192=${OLMA_WEIGHTS_192:-0.25,0.50,0.25}
export OLMA_WEIGHTS_336=${OLMA_WEIGHTS_336:-0.25,0.50,0.25}
export OLMA_WEIGHTS_720=${OLMA_WEIGHTS_720:-0.34,0.33,0.33}
exec bash "${SCRIPT_DIR}/_run_dataset.sh"
