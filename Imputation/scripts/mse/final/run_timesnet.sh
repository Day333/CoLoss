#!/usr/bin/env bash
set -euo pipefail
export MODEL_NAME=TimesNet
export LOSS_NAME=mse
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../_run_benchmark.sh" "$@"
