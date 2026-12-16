#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATASET=PEMS03
export TDALIGN_POINT_LOSS=mae
exec bash "${SCRIPT_DIR}/_run_dataset.sh"
