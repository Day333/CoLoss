#!/usr/bin/env bash
set -euo pipefail
export MODEL_NAME=PatchTST LOSS_NAME=fredf_coloss
export FREQUENCY_WEIGHT="${FREQUENCY_WEIGHT:-0.8}" CV_AUX_WEIGHT="${CV_AUX_WEIGHT:-0.1}"
export DATASETS="${DATASETS:-BeijingAir ItalyAir PhysioNet2012 ETTh1 ECL}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../_run_benchmark.sh" "$@"
