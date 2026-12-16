#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATASET=Weather
export PS_LAMBDA=1.0
export PS_PATCH_THRESHOLD=24
exec bash "${SCRIPT_DIR}/_run_dataset.sh"
