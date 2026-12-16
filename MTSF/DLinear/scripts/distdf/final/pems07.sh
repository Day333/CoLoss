#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATASET=PEMS07
export DISTDF_ALPHA=0.2
export DISTDF_VAR_WEIGHT=0.002
exec bash "${SCRIPT_DIR}/_run_dataset.sh"
