#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATASET=Traffic
export FREDF_TEMPORAL_WEIGHT=0.0
export FREDF_FREQUENCY_WEIGHT=1.0
exec bash "${SCRIPT_DIR}/_run_dataset.sh"
