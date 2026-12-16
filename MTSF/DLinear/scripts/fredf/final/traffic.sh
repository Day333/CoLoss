#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATASET=Traffic
export FREDF_TEMPORAL_WEIGHT=0.4
export FREDF_FREQUENCY_WEIGHT=0.6
exec bash "${SCRIPT_DIR}/_run_dataset.sh"
