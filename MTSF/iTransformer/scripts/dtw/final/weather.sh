#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATASET=Weather
export DTW_EPS=1e-8
exec bash "${SCRIPT_DIR}/_run_dataset.sh"
