#!/usr/bin/env bash
set -euo pipefail

: "${DATASET:?DATASET must be set by the dataset script}"

SCRIPT_DIR=${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
MODEL_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)
REPO_ROOT=$(cd "${MODEL_ROOT}/../.." && pwd)

PYTHON_BIN=${PYTHON_BIN:-python}
GPU_ID=${GPU_ID:-0}
QDF_META_LR=${QDF_META_LR:-0.01}
QDF_INNER_STEPS=${QDF_INNER_STEPS:-3}
QDF_META_STEPS=${QDF_META_STEPS:-300}
QDF_NUM_TASKS=${QDF_NUM_TASKS:-3}
QDF_AUX_BATCH_SIZE=${QDF_AUX_BATCH_SIZE:-64}
QDF_META_TYPE=${QDF_META_TYPE:-all}
QDF_BASE_LOSS=${QDF_BASE_LOSS:-MSE}
MAX_RETRIES=${MAX_RETRIES:-1}
DRY_RUN=${DRY_RUN:-0}
RUN_ROOT=${RUN_ROOT:-${REPO_ROOT}/runs/qdf/TimeFilter}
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
    patch_len=32
    e_layers=2
    d_model=512
    d_ff=512
    dropout=0.4
    top_p=0.5
    pos=1
    learning_rate=0.001
    batch_size=16
    train_epochs=15
    use_norm=1
    ;;
  Weather)
    root_path="${REPO_ROOT}/dataset/weather/"
    data_path=weather.csv
    data_name=custom
    enc_in=21
    patch_len=48
    e_layers=2
    d_model=128
    d_ff=256
    dropout=0.3
    top_p=0.5
    pos=1
    learning_rate=0.0005
    batch_size=32
    train_epochs=10
    use_norm=1
    ;;
  ETTh1)
    root_path="${REPO_ROOT}/dataset/ETT-small/"
    data_path=ETTh1.csv
    data_name=ETTh1
    enc_in=7
    patch_len=2
    e_layers=2
    d_model=128
    d_ff=256
    dropout=0.8
    top_p=0.5
    pos=0
    learning_rate=0.0001
    batch_size=32
    train_epochs=10
    use_norm=1
    ;;
  ETTh2)
    root_path="${REPO_ROOT}/dataset/ETT-small/"
    data_path=ETTh2.csv
    data_name=ETTh2
    enc_in=7
    patch_len=4
    e_layers=1
    d_model=128
    d_ff=256
    dropout=0.8
    top_p=0.0
    pos=1
    learning_rate=0.0001
    batch_size=32
    train_epochs=10
    use_norm=1
    ;;
  ETTm1)
    root_path="${REPO_ROOT}/dataset/ETT-small/"
    data_path=ETTm1.csv
    data_name=ETTm1
    enc_in=7
    patch_len=8
    e_layers=2
    d_model=256
    d_ff=256
    dropout=0.3
    top_p=0.0
    pos=1
    learning_rate=0.0001
    batch_size=32
    train_epochs=10
    use_norm=1
    ;;
  ETTm2)
    root_path="${REPO_ROOT}/dataset/ETT-small/"
    data_path=ETTm2.csv
    data_name=ETTm2
    enc_in=7
    patch_len=16
    e_layers=2
    d_model=128
    d_ff=128
    dropout=0.6
    top_p=0.0
    pos=1
    learning_rate=0.0001
    batch_size=32
    train_epochs=10
    use_norm=1
    ;;
  Traffic)
    root_path="${REPO_ROOT}/dataset/traffic/"
    data_path=traffic.csv
    data_name=custom
    enc_in=862
    patch_len=96
    e_layers=3
    d_model=512
    d_ff=2048
    dropout=0.3
    top_p=0.0
    pos=0
    learning_rate=0.001
    batch_size=16
    # QDF's support/query forward pass is the Traffic memory bottleneck.
    QDF_AUX_BATCH_SIZE=8
    train_epochs=30
    use_norm=1
    ;;
  Solar)
    root_path="${REPO_ROOT}/dataset/Solar/"
    data_path=solar_AL.txt
    data_name=Solar
    enc_in=137
    patch_len=48
    e_layers=2
    d_model=256
    d_ff=512
    top_p=0.5
    pos=1
    learning_rate=0.0005
    batch_size=32
    train_epochs=10
    use_norm=1
    ;;
  PEMS03|PEMS04|PEMS07|PEMS08)
    root_path="${REPO_ROOT}/dataset/PEMS/"
    data_path="${DATASET}.npz"
    data_name=PEMS
    e_layers=2
    d_model=512
    dropout=0.1
    pos=1
    batch_size=16
    train_epochs=20
    case "${DATASET}" in
      PEMS03)
        enc_in=358; patch_len=48; d_ff=1024; top_p=0.0
        learning_rate=0.001; use_norm=1
        ;;
      PEMS04)
        enc_in=307; patch_len=48; d_ff=1024; top_p=0.0
        learning_rate=0.0005; use_norm=0
        ;;
      PEMS07)
        enc_in=883; patch_len=96; d_ff=1024; top_p=0.0
        learning_rate=0.001; use_norm=0
        ;;
      PEMS08)
        enc_in=170; patch_len=48; d_ff=512; top_p=0.5
        learning_rate=0.001; use_norm=1
        ;;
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

declare -A final_parameter_defaults=()
for final_parameter in QDF_META_LR QDF_INNER_STEPS QDF_META_STEPS QDF_NUM_TASKS QDF_AUX_BATCH_SIZE QDF_META_TYPE QDF_BASE_LOSS; do
  final_parameter_defaults[$final_parameter]="${!final_parameter}"
done

for pred_len in "${pred_lens[@]}"; do
  for final_parameter in QDF_META_LR QDF_INNER_STEPS QDF_META_STEPS QDF_NUM_TASKS QDF_AUX_BATCH_SIZE QDF_META_TYPE QDF_BASE_LOSS; do
    final_parameter_name="${final_parameter}_${pred_len}"
    if [[ -v "$final_parameter_name" ]]; then
      printf -v "$final_parameter" '%s' "${!final_parameter_name}"
    else
      printf -v "$final_parameter" '%s' "${final_parameter_defaults[$final_parameter]}"
    fi
  done
  job_patch_len=${patch_len}
  job_e_layers=${e_layers}
  job_d_model=${d_model}
  job_d_ff=${d_ff}
  job_dropout=${dropout:-0.1}
  job_top_p=${top_p}
  if [[ "${DATASET}" == "ETTh1" && "${pred_len}" == "720" ]]; then
    job_d_ff=128
  elif [[ "${DATASET}" == "ETTh2" ]]; then
    case "${pred_len}" in
      96)  job_e_layers=1; job_patch_len=4; job_dropout=0.8; job_top_p=0.0; job_d_model=128; job_d_ff=256 ;;
      192) job_e_layers=1; job_patch_len=4; job_dropout=0.6; job_top_p=0.5; job_d_model=128; job_d_ff=256 ;;
      336) job_e_layers=2; job_patch_len=8; job_dropout=0.7; job_top_p=0.0; job_d_model=256; job_d_ff=256 ;;
      720) job_e_layers=2; job_patch_len=8; job_dropout=0.3; job_top_p=0.0; job_d_model=256; job_d_ff=256 ;;
    esac
  elif [[ "${DATASET}" == "ETTm1" ]]; then
    case "${pred_len}" in
      96) job_patch_len=8; job_dropout=0.3 ;;
      192|336) job_patch_len=8; job_dropout=0.5 ;;
      720) job_patch_len=16; job_dropout=0.7 ;;
    esac
  elif [[ "${DATASET}" == "ETTm2" && "${pred_len}" == "720" ]]; then
    job_dropout=0.8
  fi
  if [[ "${DATASET}" == "Solar" ]]; then
    case "${pred_len}" in
      96) job_dropout=0.2 ;;
      192|336) job_dropout=0.3 ;;
      720) job_dropout=0.6 ;;
    esac
  fi

  model_id="${DATASET}_${SEQ_LEN}_${pred_len}_qdf_mlr${QDF_META_LR}_inner${QDF_INNER_STEPS}_steps${QDF_META_STEPS}_tasks${QDF_NUM_TASKS}_aux${QDF_AUX_BATCH_SIZE}"
  log_file="${LOG_DIR}/${model_id}.log"
  if is_finished "${log_file}"; then
    echo "SKIP ${model_id}"
    continue
  fi

  cmd=(
    "${PYTHON_BIN}" -u "${MODEL_ROOT}/run.py"
    --task_name long_term_forecast
    --is_training 1
    --root_path "${root_path}"
    --data_path "${data_path}"
    --model_id "${model_id}"
    --model TimeFilter
    --data "${data_name}"
    --features M
    --seq_len "${SEQ_LEN}"
    --label_len 48
    --pred_len "${pred_len}"
    --e_layers "${job_e_layers}"
    --d_layers 1
    --factor 3
    --enc_in "${enc_in}"
    --dec_in "${enc_in}"
    --c_out "${enc_in}"
    --patch_len "${job_patch_len}"
    --d_model "${job_d_model}"
    --d_ff "${job_d_ff}"
    --dropout "${job_dropout}"
    --top_p "${job_top_p}"
    --pos "${pos}"
    --learning_rate "${learning_rate}"
    --batch_size "${batch_size}"
    --train_epochs "${train_epochs}"
    --patience 3
    --num_workers 4
    --use_norm "${use_norm}"
    --des Exp
    --itr 1
    --loss QDF
    --qdf_meta_lr "${QDF_META_LR}"
    --qdf_inner_steps "${QDF_INNER_STEPS}"
    --qdf_meta_steps "${QDF_META_STEPS}"
    --qdf_num_tasks "${QDF_NUM_TASKS}"
    --qdf_aux_batch_size "${QDF_AUX_BATCH_SIZE}"
    --qdf_meta_type "${QDF_META_TYPE}"
    --qdf_base_loss "${QDF_BASE_LOSS}"
    --qdf_overlap_ratio 0.0
    --qdf_reg_lambda 0.0
    --qdf_max_norm 5.0
    --qdf_first_order 1
    --qdf_meta_optimizer sgd
    --add_loss None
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
