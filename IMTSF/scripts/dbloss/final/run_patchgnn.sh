#!/usr/bin/env bash
set -euo pipefail
export LOSS_NAME=dbloss
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/../../_run.sh" PatchGNN "$@"
