#!/usr/bin/env bash
set -euo pipefail
export MODEL_NAME=BRITS
export LOSS_NAME=dbloss
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../_run_benchmark.sh" "$@"
