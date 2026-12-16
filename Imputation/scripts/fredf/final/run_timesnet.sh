#!/usr/bin/env bash
set -euo pipefail
export MODEL_NAME=TimesNet
export LOSS_NAME=fredf
export FREQUENCY_WEIGHT="${FREQUENCY_WEIGHT:-0.8}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../_run_benchmark.sh" "$@"
