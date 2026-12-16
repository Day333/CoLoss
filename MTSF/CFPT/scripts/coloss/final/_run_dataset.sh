#!/usr/bin/env bash
set -euo pipefail

: "${DATASET:?DATASET must be set by the dataset script}"

SCRIPT_DIR=${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
CFPT_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)
REPO_ROOT=$(cd "${CFPT_ROOT}/../.." && pwd)

PYTHON_BIN=${PYTHON_BIN:-python}
GPU_ID=${GPU_ID:-0}
NUM_PAIRS=${NUM_PAIRS:-4096}
MAX_RETRIES=${MAX_RETRIES:-1}
RUN_ROOT=${RUN_ROOT:-${REPO_ROOT}/runs/coloss/CFPT}
LOG_DIR=${RUN_ROOT}/logs/${DATASET}
CHECKPOINT_DIR=${RUN_ROOT}/checkpoints

SEQ_LEN=96
SEED=2025

mkdir -p "${LOG_DIR}" "${CHECKPOINT_DIR}"

case "${DATASET}" in
  Traffic)
    time_feature_types=(HourOfDay DayOfWeek)
    root_path="${REPO_ROOT}/dataset/traffic/"
    data_path=traffic.csv
    data_name=custom
    freq=h
    enc_in=862
    rda=4
    rdb=1
    ksize=5
    model_beta=0.3
    learning_rate=0.01
    batch_size=4
    e_layers=1
    d_model=512
    period=24
    ;;
  Solar)
    time_feature_types=(Synthetic)
    root_path="${REPO_ROOT}/dataset/Solar/"
    data_path=solar_AL.txt
    data_name=Solar
    freq=t
    enc_in=137
    rda=8
    rdb=1
    ksize=2
    model_beta=0.1
    learning_rate=0.01
    batch_size=16
    e_layers=2
    d_model=512
    period=24
    ;;
  PEMS03|PEMS04|PEMS07|PEMS08)
    time_feature_types=(Synthetic)
    root_path="${REPO_ROOT}/dataset/PEMS/"
    data_path="${DATASET}.npz"
    data_name=PEMS
    freq=t
    rda=4
    rdb=1
    ksize=5
    model_beta=0.3
    learning_rate=0.01
    batch_size=16
    e_layers=2
    d_model=512
    period=12
    case "${DATASET}" in
      PEMS03) enc_in=358 ;;
      PEMS04) enc_in=307 ;;
      PEMS07) enc_in=883; batch_size=8 ;;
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

for config in "${LOSS_CONFIGS[@]}"; do
  read -r pred_len loss_patchlen beta_add_loss <<< "${config}"
  alpha_add_loss=$(awk -v beta="${beta_add_loss}" 'BEGIN { printf "%.6g", 1.0 - beta }')

  job_batch_size=${batch_size}
  job_e_layers=${e_layers}
  if [[ "${DATASET}" == "Traffic" && "${pred_len}" == "720" ]]; then
    job_batch_size=16
    job_e_layers=3
  fi

  model_id="${DATASET}_${SEQ_LEN}_${pred_len}_coloss_patch${loss_patchlen}_b${beta_add_loss}_n${NUM_PAIRS}"
  log_file="${LOG_DIR}/${model_id}.log"

  if is_finished "${log_file}"; then
    echo "SKIP ${model_id}"
    continue
  fi

  cmd=(
    "${PYTHON_BIN}" -u "${CFPT_ROOT}/run.py"
    --time_feature_types "${time_feature_types[@]}"
    --task_name long_term_forecast
    --is_training 1
    --with_curve 0
    --root_path "${root_path}"
    --data_path "${data_path}"
    --model_id "${model_id}"
    --model CFPT
    --data "${data_name}"
    --features M
    --freq "${freq}"
    --seq_len "${SEQ_LEN}"
    --label_len 0
    --pred_len "${pred_len}"
    --factor 3
    --enc_in "${enc_in}"
    --dec_in "${enc_in}"
    --c_out "${enc_in}"
    --des Exp
    --rda "${rda}"
    --rdb "${rdb}"
    --ksize "${ksize}"
    --beta "${model_beta}"
    --learning_rate "${learning_rate}"
    --batch_size "${job_batch_size}"
    --e_layers "${job_e_layers}"
    --d_model "${d_model}"
    --t_layers 3
    --patience 2
    --train_epochs 10
    --num_workers 4
    --dropout 0
    --loss mse
    --period "${period}"
    --seed "${SEED}"
    --itr 1
    --checkpoints "${CHECKPOINT_DIR}/"
    --add_loss coloss
    --num_pairs "${NUM_PAIRS}"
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
