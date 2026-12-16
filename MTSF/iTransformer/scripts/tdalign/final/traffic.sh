#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATASET=Traffic
export TDALIGN_POINT_LOSS=mse
exec bash "${SCRIPT_DIR}/_run_dataset.sh"
