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
RUN_ROOT=${RUN_ROOT:-${REPO_ROOT}/runs/fredf/iTransformer}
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
    e_layers=3
    d_model=512
    d_ff=512
    batch_size=16
    learning_rate=0.0005
    use_norm=1
    ;;
  Weather)
    root_path="${REPO_ROOT}/dataset/weather/"
    data_path=weather.csv
    data_name=custom
    enc_in=21
    e_layers=3
    d_model=512
    d_ff=512
    batch_size=32
    learning_rate=0.0001
    use_norm=1
    ;;
  ETTh1)
    root_path="${REPO_ROOT}/dataset/ETT-small/"
    data_path=ETTh1.csv
    data_name=ETTh1
    enc_in=7
    e_layers=2
    d_model=256
    d_ff=256
    batch_size=32
    learning_rate=0.0001
    use_norm=1
    ;;
  ETTh2)
    root_path="${REPO_ROOT}/dataset/ETT-small/"
    data_path=ETTh2.csv
    data_name=ETTh2
    enc_in=7
    e_layers=2
    d_model=128
    d_ff=128
    batch_size=32
    learning_rate=0.0001
    use_norm=1
    ;;
  ETTm1|ETTm2)
    root_path="${REPO_ROOT}/dataset/ETT-small/"
    data_path="${DATASET}.csv"
    data_name="${DATASET}"
    enc_in=7
    e_layers=2
    d_model=128
    d_ff=128
    batch_size=32
    learning_rate=0.0001
    use_norm=1
    ;;
  Traffic)
    root_path="${REPO_ROOT}/dataset/traffic/"
    data_path=traffic.csv
    data_name=custom
    enc_in=862
    e_layers=4
    d_model=512
    d_ff=512
    batch_size=16
    learning_rate=0.001
    use_norm=1
    ;;
  Solar)
    root_path="${REPO_ROOT}/dataset/Solar/"
    data_path=solar_AL.txt
    data_name=Solar
    enc_in=137
    e_layers=2
    d_model=512
    d_ff=512
    batch_size=32
    learning_rate=0.0005
    use_norm=1
    ;;
  PEMS03)
    root_path="${REPO_ROOT}/dataset/PEMS/"
    data_path=PEMS03.npz
    data_name=PEMS
    enc_in=358
    e_layers=4
    d_model=512
    d_ff=512
    batch_size=32
    learning_rate=0.001
    use_norm=1
    ;;
  PEMS04)
    root_path="${REPO_ROOT}/dataset/PEMS/"
    data_path=PEMS04.npz
    data_name=PEMS
    enc_in=307
    e_layers=4
    d_model=1024
    d_ff=1024
    batch_size=32
    learning_rate=0.0005
    use_norm=0
    ;;
  PEMS07|PEMS08)
    root_path="${REPO_ROOT}/dataset/PEMS/"
    data_path="${DATASET}.npz"
    data_name=PEMS
    e_layers=2
    d_model=512
    d_ff=512
    batch_size=32
    learning_rate=0.0001
    use_norm=1
    if [[ "${DATASET}" == "PEMS07" ]]; then enc_in=883; else enc_in=170; fi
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
  job_e_layers=${e_layers}
  job_batch_size=${batch_size}
  job_learning_rate=${learning_rate}
  job_use_norm=${use_norm}
  job_d_model=${d_model}
  job_d_ff=${d_ff}
  if [[ "${DATASET}" == "ETTh1" && ("${pred_len}" == "336" || "${pred_len}" == "720") ]]; then
    job_d_model=512
    job_d_ff=512
  elif [[ ("${DATASET}" == "PEMS07" || "${DATASET}" == "PEMS08") && "${pred_len}" == "48" ]]; then
    job_e_layers=4
    job_batch_size=16
    job_learning_rate=0.001
    job_use_norm=0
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
    --is_training 1
    --root_path "${root_path}"
    --data_path "${data_path}"
    --model_id "${model_id}"
    --model iTransformer
    --data "${data_name}"
    --features M
    --seq_len "${SEQ_LEN}"
    --label_len 48
    --pred_len "${pred_len}"
    --e_layers "${job_e_layers}"
    --d_layers 1
    --factor 1
    --enc_in "${enc_in}"
    --dec_in "${enc_in}"
    --c_out "${enc_in}"
    --n_heads 8
    --d_model "${job_d_model}"
    --d_ff "${job_d_ff}"
    --batch_size "${job_batch_size}"
    --learning_rate "${job_learning_rate}"
    --use_norm "${job_use_norm}"
    --train_epochs 10
    --patience 3
    --num_workers 4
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
