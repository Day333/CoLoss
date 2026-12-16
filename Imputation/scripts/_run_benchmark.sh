#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python}
DATA_ROOT=${DATA_ROOT:-${REPO_ROOT}/dataset/Imputation}
RUN_ROOT=${RUN_ROOT:-${REPO_ROOT}/runs/imputation}
GPU_ID=${GPU_ID:-0}
SEED=${SEED:-2026}
MODEL_NAME=${MODEL_NAME:-iTransformer}
LOSS_NAME=${LOSS_NAME:-mse}
read -r -a datasets <<< "${DATASETS:-ETTh1 ETTh2 ETTm1 ETTm2 ECL BeijingAir ItalyAir PhysioNet2012}"
read -r -a mask_rates <<< "${MASK_RATES:-0.125 0.25 0.375 0.5}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

case "${MODEL_NAME}" in
  iTransformer)
    model_args=(--d-model "${D_MODEL:-128}" --d-ff "${D_FF:-128}"
                --n-heads "${N_HEADS:-8}" --e-layers "${E_LAYERS:-2}")
    ;;
  DLinear)
    model_args=(--moving-avg "${MOVING_AVG:-25}")
    if [[ "${INDIVIDUAL:-0}" == 1 ]]; then
      model_args+=(--individual)
    fi
    ;;
  TimesNet)
    model_args=(--d-model "${D_MODEL:-128}" --d-ff "${D_FF:-128}" --e-layers "${E_LAYERS:-2}"
                --top-k "${TOP_K:-5}" --num-kernels "${NUM_KERNELS:-6}")
    ;;
  PatchTST)
    model_args=(--d-model "${D_MODEL:-128}" --d-ff "${D_FF:-128}"
                --n-heads "${N_HEADS:-8}" --e-layers "${E_LAYERS:-2}")
    ;;
  BRITS)
    model_args=(--hidden-size "${HIDDEN_SIZE:-64}"
                --reconstruction-weight "${RECONSTRUCTION_WEIGHT:-1}"
                --consistency-weight "${CONSISTENCY_WEIGHT:-0.1}")
    ;;
  GRIN)
    model_args=(--hidden-size "${HIDDEN_SIZE:-64}" --d-ff "${D_FF:-64}"
                --graph-layers "${GRAPH_LAYERS:-1}" --graph-kernel-size "${GRAPH_KERNEL_SIZE:-2}"
                --graph-decoder-order "${GRAPH_DECODER_ORDER:-1}" --graph-embedding-size "${GRAPH_EMBEDDING_SIZE:-8}"
                --dropout "${DROPOUT:-0}" --graph-threshold "${GRAPH_THRESHOLD:-0.1}"
                --graph-top-k "${GRAPH_TOP_K:-8}" --graph-min-overlap "${GRAPH_MIN_OVERLAP:-3}"
                --auxiliary-weight "${AUXILIARY_WEIGHT:-1}")
    if [[ -n "${ADJACENCY_PATH:-}" ]]; then model_args+=(--adjacency-path "${ADJACENCY_PATH}"); fi
    ;;
  *) echo "Unsupported model: ${MODEL_NAME}" >&2; exit 2 ;;
esac

for dataset in "${datasets[@]}"; do
  case "${dataset}" in
    BeijingAir) default_seq_len=24 ;;
    ItalyAir) default_seq_len=12 ;;
    PhysioNet2012) default_seq_len=48 ;;
    *) default_seq_len=96 ;;
  esac
  seq_len=${SEQ_LEN:-${default_seq_len}}
  if (( seq_len >= 16 && seq_len % 16 == 0 )); then
    default_loss_patch_len=16
  else
    default_loss_patch_len=$(( seq_len < 12 ? seq_len : 12 ))
  fi
  case "${dataset}" in
    BeijingAir|ItalyAir|PhysioNet2012) default_stride=${seq_len} ;;
    *) default_stride=1 ;;
  esac
  dataset_model_args=("${model_args[@]}")
  if [[ "${MODEL_NAME}" == PatchTST ]]; then
    if (( seq_len < 16 )); then
      default_patch_len=$(( seq_len < 4 ? seq_len : 4 ))
      default_patch_stride=$(( default_patch_len / 2 > 0 ? default_patch_len / 2 : 1 ))
    else
      default_patch_len=16; default_patch_stride=8
    fi
    dataset_model_args+=(--patch-len "${PATCH_LEN:-${default_patch_len}}" --patch-stride "${PATCH_STRIDE:-${default_patch_stride}}")
  fi
  for mask_rate in "${mask_rates[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" -u -m Imputation.run train \
      --model "${MODEL_NAME}" --loss "${LOSS_NAME}" \
      --frequency-weight "${FREQUENCY_WEIGHT:-0.5}" \
      --db-alpha "${DB_ALPHA:-0.2}" --db-beta "${DB_BETA:-0.5}" \
      --cv-alpha "${CV_ALPHA:-0.4}" --cv-beta "${CV_BETA:-0.6}" \
      --cv-aux-weight "${CV_AUX_WEIGHT:-0.1}" \
      --loss-patch-len "${LOSS_PATCH_LEN:-${default_loss_patch_len}}" --num-pairs "${NUM_PAIRS:-4096}" \
      --dataset "${dataset}" --data-root "${DATA_ROOT}" --output-root "${RUN_ROOT}" \
      --seq-len "${seq_len}" --stride "${STRIDE:-${default_stride}}" --split-seed "${SPLIT_SEED:-2026}" \
      --mask-rate "${mask_rate}" --mask-seed "${SEED}" --seed "${SEED}" \
      --batch-size "${BATCH_SIZE:-16}" --learning-rate "${LEARNING_RATE:-0.001}" \
      --epochs "${EPOCHS:-10}" --patience "${PATIENCE:-3}" "${dataset_model_args[@]}" "$@"
  done
done
