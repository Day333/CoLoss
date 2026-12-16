#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATASET=Traffic
export QDF_META_LR=0.01
export QDF_INNER_STEPS=3
exec bash "${SCRIPT_DIR}/_run_dataset.sh"
