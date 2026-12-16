#!/usr/bin/env bash
set -euo pipefail

: "${DATASET:?DATASET must be set by the dataset script}"

SCRIPT_DIR=${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
MODEL_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)
REPO_ROOT=$(cd "${MODEL_ROOT}/../.." && pwd)

PYTHON_BIN=${PYTHON_BIN:-python}
GPU_ID=${GPU_ID:-0}
: "${FREDF_TEMPORAL_WEIGHT:?FREDF_TEMPORAL_WEIGHT must be set by the dataset script}"
: "${FREDF_FREQUENCY_WEIGHT:?FREDF_FREQUENCY_WEIGHT must be set by the dataset script}"
MAX_RETRIES=${MAX_RETRIES:-1}
DRY_RUN=${DRY_RUN:-0}
RUN_ROOT=${RUN_ROOT:-${REPO_ROOT}/runs/fredf/CFPT}
LOG_DIR=${RUN_ROOT}/logs/${DATASET}
CHECKPOINT_DIR=${RUN_ROOT}/checkpoints
WORK_DIR=${RUN_ROOT}/work

SEQ_LEN=96
SEED=2025
mkdir -p "${LOG_DIR}" "${CHECKPOINT_DIR}" "${WORK_DIR}"

case "${DATASET}" in
  ECL)
    time_feature_types=(HourOfDay DayOfWeek)
    root_path="${REPO_ROOT}/dataset/electricity/"
    data_path=electricity.csv
    data_name=custom
    freq=h
    enc_in=321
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
  Weather)
    time_feature_types=(HourOfDay SeasonOfYear)
    root_path="${REPO_ROOT}/dataset/weather/"
    data_path=weather.csv
    data_name=custom
    freq=t
    enc_in=21
    rda=4
    rdb=1
    ksize=5
    model_beta=0.6
    learning_rate=0.005
    batch_size=128
    e_layers=3
    d_model=512
    period=24
    ;;
  ETTh1)
    time_feature_types=(HourOfDay)
    root_path="${REPO_ROOT}/dataset/ETT-small/"
    data_path=ETTh1.csv
    data_name=ETTh1
    freq=h
    enc_in=7
    rda=1
    rdb=1
    ksize=3
    model_beta=0.5
    learning_rate=0.0001
    batch_size=8
    e_layers=3
    d_model=512
    period=24
    ;;
  ETTh2)
    time_feature_types=(HourOfDay)
    root_path="${REPO_ROOT}/dataset/ETT-small/"
    data_path=ETTh2.csv
    data_name=ETTh2
    freq=h
    enc_in=7
    rda=1
    rdb=1
    ksize=2
    model_beta=0.6
    learning_rate=0.0001
    batch_size=4
    e_layers=1
    d_model=256
    period=24
    ;;
  ETTm1)
    time_feature_types=(MinuteOfHour HourOfDay)
    root_path="${REPO_ROOT}/dataset/ETT-small/"
    data_path=ETTm1.csv
    data_name=ETTm1
    freq=h
    enc_in=7
    rda=1
    rdb=1
    ksize=2
    model_beta=0.6
    learning_rate=0.0001
    batch_size=16
    e_layers=3
    d_model=1024
    period=24
    ;;
  ETTm2)
    time_feature_types=(HourOfDay)
    root_path="${REPO_ROOT}/dataset/ETT-small/"
    data_path=ETTm2.csv
    data_name=ETTm2
    freq=h
    enc_in=7
    rda=1
    rdb=1
    ksize=2
    model_beta=0.3
    learning_rate=0.0001
    batch_size=4
    e_layers=1
    d_model=512
    period=24
    ;;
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

if [[ "${DATASET}" == PEMS* ]]; then
  pred_lens=(12 24 48)
else
  pred_lens=(96 192 336 720)
fi

is_finished() {
  local log_file=$1
  [[ -f "${log_file}" ]] &&
    grep -aEq 'mse:[[:space:]]*[0-9.eE+-]+,[[:space:]]*mae:[[:space:]]*[0-9.eE+-]+' "${log_file}"
}

failures=0
cd "${WORK_DIR}"

for pred_len in "${pred_lens[@]}"; do
  job_batch_size=${batch_size}
  job_e_layers=${e_layers}
  job_d_model=${d_model}
  job_ksize=${ksize}
  job_model_beta=${model_beta}
  job_time_feature_types=("${time_feature_types[@]}")
  if [[ "${DATASET}" == "Traffic" && "${pred_len}" == "720" ]]; then
    job_batch_size=16
    job_e_layers=3
  elif [[ "${DATASET}" == "ECL" && ("${pred_len}" == "336" || "${pred_len}" == "720") ]]; then
    job_time_feature_types=(HourOfDay DayOfWeek SeasonOfYear)
  elif [[ "${DATASET}" == "Weather" ]]; then
    case "${pred_len}" in
      96)  job_model_beta=0.6; job_d_model=512; job_batch_size=128; job_e_layers=3; job_ksize=5 ;;
      192) job_model_beta=0.6; job_d_model=256; job_batch_size=128; job_e_layers=3; job_ksize=2 ;;
      336) job_model_beta=0.9; job_d_model=256; job_batch_size=128; job_e_layers=3; job_ksize=5 ;;
      720) job_model_beta=0.9; job_d_model=128; job_batch_size=128; job_e_layers=3; job_ksize=5 ;;
    esac
  elif [[ "${DATASET}" == "ETTh1" ]]; then
    case "${pred_len}" in
      96)  job_model_beta=0.5; job_batch_size=8; job_ksize=3 ;;
      192) job_model_beta=0.5; job_batch_size=16; job_ksize=3 ;;
      336) job_model_beta=0.7; job_batch_size=16; job_ksize=5 ;;
      720) job_model_beta=0.3; job_batch_size=16; job_ksize=2 ;;
    esac
  elif [[ "${DATASET}" == "ETTh2" ]]; then
    case "${pred_len}" in
      96)  job_model_beta=0.6; job_d_model=256; job_batch_size=4; job_ksize=2; job_e_layers=1 ;;
      192) job_model_beta=0.4; job_d_model=1024; job_batch_size=16; job_ksize=2; job_e_layers=1 ;;
      336) job_model_beta=0.9; job_d_model=512; job_batch_size=128; job_ksize=3; job_e_layers=6 ;;
      720) job_model_beta=0.4; job_d_model=1024; job_batch_size=32; job_ksize=2; job_e_layers=1
           job_time_feature_types=(HourOfDay MonthOfYear SeasonOfYear) ;;
    esac
  elif [[ "${DATASET}" == "ETTm1" ]]; then
    case "${pred_len}" in
      96)  job_model_beta=0.6; job_batch_size=16; job_d_model=1024; job_e_layers=3 ;;
      192) job_model_beta=0.9; job_batch_size=8; job_d_model=512; job_e_layers=1 ;;
      336) job_model_beta=0.9; job_batch_size=8; job_d_model=256; job_e_layers=1 ;;
      720) job_model_beta=0.9; job_batch_size=8; job_d_model=512; job_e_layers=1 ;;
    esac
  fi

  model_id="${DATASET}_${SEQ_LEN}_${pred_len}_fredf_t${FREDF_TEMPORAL_WEIGHT}_f${FREDF_FREQUENCY_WEIGHT}"

  add_loss_name=None
  cv_flags=()
  if [[ -n "${CV_AUX_WEIGHT:-}" ]]; then
    cv_aux_weight_override="CV_AUX_WEIGHT_${pred_len}"
    cv_aux_weight=${!cv_aux_weight_override:-${CV_AUX_WEIGHT}}
    cv_patch_len=${CV_PATCH_LEN:-16}
    if [[ "${DATASET}" == PEMS* && -z "${CV_PATCH_LEN:-}" ]]; then cv_patch_len=12; fi
    if ! [[ "${cv_patch_len}" =~ ^[1-9][0-9]*$ ]] ||
       (( cv_patch_len > pred_len || pred_len % cv_patch_len != 0 )); then
      echo "CV_PATCH_LEN must be a positive divisor of prediction length ${pred_len}" >&2
      exit 2
    fi
    add_loss_name=coloss
    cv_flags=(--alpha_add_loss 1.0 --beta_add_loss "${cv_aux_weight}"
              --loss_patchlen "$((pred_len / cv_patch_len))" --num_pairs "${CV_NUM_PAIRS:-4096}")
    model_id+="_coloss_w${cv_aux_weight}_p${cv_patch_len}_n${CV_NUM_PAIRS:-4096}"
  fi
  log_file="${LOG_DIR}/${model_id}.log"
  if is_finished "${log_file}"; then
    echo "SKIP ${model_id}"
    continue
  fi

  cmd=(
    "${PYTHON_BIN}" -u "${MODEL_ROOT}/run.py"
    --time_feature_types "${job_time_feature_types[@]}"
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
    --rda "${rda}"
    --rdb "${rdb}"
    --ksize "${job_ksize}"
    --beta "${job_model_beta}"
    --learning_rate "${learning_rate}"
    --batch_size "${job_batch_size}"
    --e_layers "${job_e_layers}"
    --d_model "${job_d_model}"
    --t_layers 3
    --patience 2
    --train_epochs 10
    --num_workers 4
    --dropout 0
    --period "${period}"
    --seed "${SEED}"
    --des Exp
    --itr 1
    --loss FreDF
    --fredf_temporal_weight "${FREDF_TEMPORAL_WEIGHT}"
    --fredf_frequency_weight "${FREDF_FREQUENCY_WEIGHT}"
    --add_loss "${add_loss_name}"
    "${cv_flags[@]}"
    --checkpoints "${CHECKPOINT_DIR}/"
  )

  if [[ "${DRY_RUN}" == "1" ]]; then
    printf 'DRY_RUN'
    printf ' %q' "${cmd[@]}"
    printf '\n'
    continue
  fi

  success=0
  for ((attempt = 0; attempt <= MAX_RETRIES; attempt++)); do
    echo "START ${model_id} GPU=${GPU_ID} attempt=$((attempt + 1)) $(date '+%F %T')"
    if CUDA_VISIBLE_DEVICES="${GPU_ID}" "${cmd[@]}" > "${log_file}" 2>&1 &&
      is_finished "${log_file}"; then
      echo "DONE ${model_id} $(grep -aE 'mse:.*, mae:' "${log_file}" | tail -1)"
      success=1
      break
    fi
    echo "FAILED ${model_id} attempt=$((attempt + 1)); see ${log_file}" >&2
  done
  if (( success == 0 )); then failures=$((failures + 1)); fi
done

echo "FINISHED dataset=${DATASET} failures=${failures} $(date '+%F %T')"
exit "${failures}"
