#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATASET=Traffic
export DBLOSS_ALPHA=0.2
export DBLOSS_BETA=0.6
exec bash "${SCRIPT_DIR}/_run_dataset.sh"
