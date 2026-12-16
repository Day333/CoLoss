#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATASET=PEMS03
export QDF_META_LR=0.01
export QDF_INNER_STEPS=3
export QDF_META_LR_12=0.015
export QDF_INNER_STEPS_12=2
export QDF_META_STEPS_12=200
export QDF_NUM_TASKS_12=3
export QDF_AUX_BATCH_SIZE_12=64
export QDF_META_TYPE_12=all
export QDF_BASE_LOSS_12=MSE
export QDF_META_LR_24=0.015
export QDF_INNER_STEPS_24=2
export QDF_META_STEPS_24=200
export QDF_NUM_TASKS_24=3
export QDF_AUX_BATCH_SIZE_24=64
export QDF_META_TYPE_24=all
export QDF_BASE_LOSS_24=MSE
export QDF_META_LR_48=0.015
export QDF_INNER_STEPS_48=1
export QDF_META_STEPS_48=200
export QDF_NUM_TASKS_48=3
export QDF_AUX_BATCH_SIZE_48=64
export QDF_META_TYPE_48=all
export QDF_BASE_LOSS_48=MSE
exec bash "${SCRIPT_DIR}/_run_dataset.sh"
