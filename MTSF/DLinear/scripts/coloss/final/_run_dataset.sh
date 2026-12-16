#!/usr/bin/env bash
set -euo pipefail

: "${DATASET:?DATASET must be set by the dataset script}"

SCRIPT_DIR=${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
DLINEAR_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)
REPO_ROOT=$(cd "${DLINEAR_ROOT}/../.." && pwd)

PYTHON_BIN=${PYTHON_BIN:-python}
GPU_ID=${GPU_ID:-0}
NUM_PAIRS=${NUM_PAIRS:-4096}
MAX_RETRIES=${MAX_RETRIES:-1}
RUN_ROOT=${RUN_ROOT:-${REPO_ROOT}/runs/coloss/DLinear}
LOG_DIR=${RUN_ROOT}/logs/${DATASET}
CHECKPOINT_DIR=${RUN_ROOT}/checkpoints
WORK_DIR=${RUN_ROOT}/work

SEQ_LEN=96

mkdir -p "${LOG_DIR}" "${CHECKPOINT_DIR}" "${WORK_DIR}"

case "${DATASET}" in
  ECL)
    root_path="${REPO_ROOT}/dataset/electricity/"
    data_path=electricity.csv
    data_name=custom
    enc_in=321
    batch_size=32
    learning_rate=0.005
    ;;
  Weather)
    root_path="${REPO_ROOT}/dataset/weather/"
    data_path=weather.csv
    data_name=custom
    enc_in=21
    batch_size=32
    learning_rate=0.005
    ;;
  ETTh1|ETTh2|ETTm1|ETTm2)
    root_path="${REPO_ROOT}/dataset/ETT-small/"
    data_path="${DATASET}.csv"
    data_name="${DATASET}"
    enc_in=7
    batch_size=32
    learning_rate=0.005
    ;;
  Traffic)
    root_path="${REPO_ROOT}/dataset/traffic/"
    data_path=traffic.csv
    data_name=custom
    enc_in=862
    batch_size=32
    learning_rate=0.005
    ;;
  Solar)
    root_path="${REPO_ROOT}/dataset/Solar/"
    data_path=solar_AL.txt
    data_name=Solar
    enc_in=137
    batch_size=32
    learning_rate=0.0001
    ;;
  PEMS03|PEMS04|PEMS07|PEMS08)
    root_path="${REPO_ROOT}/dataset/PEMS/"
    data_path="${DATASET}.npz"
    data_name=PEMS
    batch_size=16
    learning_rate=0.0001
    case "${DATASET}" in
      PEMS03) enc_in=358 ;;
      PEMS04) enc_in=307 ;;
      PEMS07) enc_in=883; batch_size=4 ;;
      PEMS08) enc_in=170 ;;
    esac
    ;;
  *)
    echo "Unsupported dataset: ${DATASET}" >&2
    exit 2
    ;;
esac

is_finished() {
  local log_file=$1
  [[ -f "${log_file}" ]] &&
    grep -aEq 'mse:[[:space:]]*[0-9.eE+-]+,[[:space:]]*mae:[[:space:]]*[0-9.eE+-]+' "${log_file}"
}

failures=0
cd "${WORK_DIR}"

for config in "${LOSS_CONFIGS[@]}"; do
  read -r pred_len loss_patchlen beta_add_loss <<< "${config}"
  alpha_add_loss=$(awk -v beta="${beta_add_loss}" 'BEGIN { printf "%.6g", 1.0 - beta }')

  job_batch_size=${batch_size}
  job_learning_rate=${learning_rate}
  if [[ "${DATASET}" == "Traffic" || "${DATASET}" == "ECL" || "${DATASET}" == "Weather" || "${DATASET}" == ETT* ]]; then
    case "${pred_len}" in
      96)  job_batch_size=32; job_learning_rate=0.005 ;;
      192) job_batch_size=64; job_learning_rate=0.001 ;;
      336) job_batch_size=32; job_learning_rate=0.005 ;;
      720) job_batch_size=64; job_learning_rate=0.0001 ;;
    esac
  fi

  if [[ "${DATASET}" == Traffic && "${pred_len}" == 720 ]]; then
    job_learning_rate=0.001
  fi

  learning_rate_key="LEARNING_RATE_${pred_len}"
  batch_size_key="BATCH_SIZE_${pred_len}"
  num_pairs_key="NUM_PAIRS_${pred_len}"
  job_num_pairs=${NUM_PAIRS}
  if [[ -v "${learning_rate_key}" ]]; then job_learning_rate="${!learning_rate_key}"; fi
  if [[ -v "${batch_size_key}" ]]; then job_batch_size="${!batch_size_key}"; fi
  if [[ -v "${num_pairs_key}" ]]; then job_num_pairs="${!num_pairs_key}"; fi

  model_id="${DATASET}_${SEQ_LEN}_${pred_len}_coloss_patch${loss_patchlen}_b${beta_add_loss}_n${job_num_pairs}"
  if [[ -v "${learning_rate_key}" || ( "${DATASET}" == Traffic && "${pred_len}" == 720 ) ]]; then
    model_id="${model_id}_lr${job_learning_rate}"
  fi
  log_file="${LOG_DIR}/${model_id}.log"

  if is_finished "${log_file}"; then
    echo "SKIP ${model_id}"
    continue
  fi

  cmd=(
    "${PYTHON_BIN}" -u "${DLINEAR_ROOT}/run.py"
    --task_name long_term_forecast
    --is_training 1
    --root_path "${root_path}"
    --data_path "${data_path}"
    --model_id "${model_id}"
    --model DLinear
    --data "${data_name}"
    --features M
    --seq_len "${SEQ_LEN}"
    --label_len 48
    --pred_len "${pred_len}"
    --e_layers 2
    --d_layers 1
    --factor 3
    --enc_in "${enc_in}"
    --dec_in "${enc_in}"
    --c_out "${enc_in}"
    --des Exp
    --itr 1
    --batch_size "${job_batch_size}"
    --d_ff 2048
    --d_model 512
    --learning_rate "${job_learning_rate}"
    --train_epochs 10
    --patience 3
    --num_workers 4
    --loss MSE
    --checkpoints "${CHECKPOINT_DIR}/"
    --add_loss coloss
    --num_pairs "${job_num_pairs}"
    --loss_patchlen "${loss_patchlen}"
    --alpha_add_loss "${alpha_add_loss}"
    --beta_add_loss "${beta_add_loss}"
  )

  success=0
  for ((attempt = 0; attempt <= MAX_RETRIES; attempt++)); do
    echo "START ${model_id} GPU=${GPU_ID} attempt=$((attempt + 1)) $(date '+%F %T')"
    if CUDA_VISIBLE_DEVICES="${GPU_ID}" "${cmd[@]}" > "${log_file}" 2>&1 && is_finished "${log_file}"; then
      echo "DONE ${model_id} $(grep -aE 'mse:.*, mae:' "${log_file}" | tail -1)"
      success=1
      break
    fi
    echo "FAILED ${model_id} attempt=$((attempt + 1)); see ${log_file}" >&2
  done

  if (( success == 0 )); then
    failures=$((failures + 1))
  fi
done

echo "FINISHED dataset=${DATASET} failures=${failures} $(date '+%F %T')"
exit "${failures}"
