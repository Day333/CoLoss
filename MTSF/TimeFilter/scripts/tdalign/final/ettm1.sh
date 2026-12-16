#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATASET=ETTm1
export TDALIGN_POINT_LOSS=mse
exec bash "${SCRIPT_DIR}/_run_dataset.sh"
