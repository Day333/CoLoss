#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export CV_AUX_WEIGHT="${CV_AUX_WEIGHT:-0.1}"
export RUN_ROOT="${RUN_ROOT:-${SCRIPT_DIR}/../../../../../runs/tdalign_coloss/iTransformer}"
exec bash "${SCRIPT_DIR}/../../tdalign/final/traffic.sh"
