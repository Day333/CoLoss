#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -z "${CV_AUX_WEIGHT:-}" ]]; then
  export CV_AUX_WEIGHT_192="${CV_AUX_WEIGHT_192:-0.05}"
  export CV_AUX_WEIGHT_336="${CV_AUX_WEIGHT_336:-0.05}"
  export CV_AUX_WEIGHT_720="${CV_AUX_WEIGHT_720:-0.05}"
fi
export CV_AUX_WEIGHT="${CV_AUX_WEIGHT:-0.1}"
export RUN_ROOT="${RUN_ROOT:-${SCRIPT_DIR}/../../../../../runs/tdalign_coloss/iTransformer}"
exec bash "${SCRIPT_DIR}/../../tdalign/final/etth1.sh"
