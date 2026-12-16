#!/usr/bin/env bash
set -euo pipefail
export MODEL_NAME=PatchTST
export LOSS_NAME=fredf
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../_run_benchmark.sh" "$@"
