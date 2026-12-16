#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export MODEL_NAME=iTransformer LOSS_NAME=mse
exec bash "${SCRIPT_DIR}/../../_run_benchmark.sh" "$@"
