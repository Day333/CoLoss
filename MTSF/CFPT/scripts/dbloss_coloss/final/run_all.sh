#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
for dataset in ecl weather etth1 etth2 ettm1 ettm2 traffic solar pems03 pems04 pems07 pems08; do
  bash "${SCRIPT_DIR}/${dataset}.sh"
done
