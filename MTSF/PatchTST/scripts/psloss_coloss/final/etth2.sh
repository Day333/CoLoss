#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -z "${CV_AUX_WEIGHT:-}" ]]; then
  export CV_AUX_WEIGHT_96="${CV_AUX_WEIGHT_96:-0.6}"
  export CV_AUX_WEIGHT_336="${CV_AUX_WEIGHT_336:-0.6}"
fi
export CV_AUX_WEIGHT="${CV_AUX_WEIGHT:-0.1}"
export RUN_ROOT="${RUN_ROOT:-${SCRIPT_DIR}/../../../../../runs/psloss_coloss/PatchTST}"
exec bash "${SCRIPT_DIR}/../../psloss/final/etth2.sh"
