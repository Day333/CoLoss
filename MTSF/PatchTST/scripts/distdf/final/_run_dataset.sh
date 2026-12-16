#!/usr/bin/env bash
set -euo pipefail

: "${DATASET:?DATASET must be set by the dataset script}"

SCRIPT_DIR=${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
MODEL_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)
REPO_ROOT=$(cd "${MODEL_ROOT}/../.." && pwd)

PYTHON_BIN=${PYTHON_BIN:-python}
GPU_ID=${GPU_ID:-0}
DISTDF_ALPHA=${DISTDF_ALPHA:-0.1}
DISTDF_VAR_WEIGHT=${DISTDF_VAR_WEIGHT:-0.002}
DISTDF_MEAN_WEIGHT=${DISTDF_MEAN_WEIGHT:-1.0}
DISTDF_COVARIANCE_REG=${DISTDF_COVARIANCE_REG:-0.005}
DISTDF_JOINT_FORECAST=${DISTDF_JOINT_FORECAST:-1}
MAX_RETRIES=${MAX_RETRIES:-1}
DRY_RUN=${DRY_RUN:-0}
RUN_ROOT=${RUN_ROOT:-${REPO_ROOT}/runs/distdf/PatchTST}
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
    batch_size=16
    d_ff=2048
    top_k=5
    e_layers=2
    n_heads=8
    train_epochs=10
    ;;
  Weather)
    root_path="${REPO_ROOT}/dataset/weather/"
    data_path=weather.csv
    data_name=custom
    enc_in=21
    batch_size=32
    d_ff=2048
    top_k=5
    e_layers=2
    n_heads=4
    train_epochs=3
    ;;
  ETTh1)
    root_path="${REPO_ROOT}/dataset/ETT-small/"
    data_path=ETTh1.csv
    data_name=ETTh1
    enc_in=7
    batch_size=32
    d_ff=2048
    top_k=5
    e_layers=1
    n_heads=2
    train_epochs=10
    ;;
  ETTh2)
    root_path="${REPO_ROOT}/dataset/ETT-small/"
    data_path=ETTh2.csv
    data_name=ETTh2
    enc_in=7
    batch_size=32
    d_ff=2048
    top_k=5
    e_layers=3
    n_heads=4
    train_epochs=10
    ;;
  ETTm1|ETTm2)
    root_path="${REPO_ROOT}/dataset/ETT-small/"
    data_path="${DATASET}.csv"
    data_name="${DATASET}"
    enc_in=7
    batch_size=32
    d_ff=2048
    top_k=5
    e_layers=1
    n_heads=2
    train_epochs=10
    ;;
  Traffic)
    root_path="${REPO_ROOT}/dataset/traffic/"
    data_path=traffic.csv
    data_name=custom
    enc_in=862
    batch_size=4
    d_ff=512
    top_k=5
    e_layers=2
    n_heads=8
    train_epochs=10
    ;;
  Solar)
    root_path="${REPO_ROOT}/dataset/Solar/"
    data_path=solar_AL.txt
    data_name=Solar
    enc_in=137
    batch_size=32
    d_ff=2048
    top_k=5
    e_layers=2
    n_heads=8
    train_epochs=10
    ;;
  PEMS03|PEMS04|PEMS07|PEMS08)
    root_path="${REPO_ROOT}/dataset/PEMS/"
    data_path="${DATASET}.npz"
    data_name=PEMS
    batch_size=16
    d_ff=2048
    top_k=5
    e_layers=2
    n_heads=8
    train_epochs=10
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
for final_parameter in DISTDF_ALPHA DISTDF_VAR_WEIGHT DISTDF_MEAN_WEIGHT DISTDF_COVARIANCE_REG DISTDF_JOINT_FORECAST; do
  final_parameter_defaults[$final_parameter]="${!final_parameter}"
done

for pred_len in "${pred_lens[@]}"; do
  for final_parameter in DISTDF_ALPHA DISTDF_VAR_WEIGHT DISTDF_MEAN_WEIGHT DISTDF_COVARIANCE_REG DISTDF_JOINT_FORECAST; do
    final_parameter_name="${final_parameter}_${pred_len}"
    if [[ -v "$final_parameter_name" ]]; then
      printf -v "$final_parameter" '%s' "${!final_parameter_name}"
    else
      printf -v "$final_parameter" '%s' "${final_parameter_defaults[$final_parameter]}"
    fi
  done
  job_e_layers=${e_layers}
  job_n_heads=${n_heads}
  job_batch_size=${batch_size}
  if [[ "${DATASET}" == "ETTh1" ]]; then
    case "${pred_len}" in
      96) job_n_heads=2 ;;
      192|336) job_n_heads=8 ;;
      720) job_n_heads=16 ;;
    esac
  elif [[ "${DATASET}" == "ETTm1" ]]; then
    case "${pred_len}" in
      96) job_e_layers=1; job_n_heads=2; job_batch_size=32 ;;
      192) job_e_layers=3; job_n_heads=2; job_batch_size=128 ;;
      336) job_e_layers=1; job_n_heads=4; job_batch_size=128 ;;
      720) job_e_layers=3; job_n_heads=4; job_batch_size=128 ;;
    esac
  elif [[ "${DATASET}" == "ETTm2" ]]; then
    case "${pred_len}" in
      96) job_e_layers=3; job_n_heads=16; job_batch_size=32 ;;
      192) job_e_layers=3; job_n_heads=2; job_batch_size=128 ;;
      336) job_e_layers=1; job_n_heads=4; job_batch_size=32 ;;
      720) job_e_layers=3; job_n_heads=4; job_batch_size=128 ;;
    esac
  elif [[ "${DATASET}" == "Weather" ]]; then
    case "${pred_len}" in
      96) job_n_heads=4 ;;
      192) job_n_heads=16 ;;
      336|720) job_n_heads=4; job_batch_size=128 ;;
    esac
  fi

  model_id="${DATASET}_${SEQ_LEN}_${pred_len}_distdf_a${DISTDF_ALPHA}_v${DISTDF_VAR_WEIGHT}"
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
    --model PatchTST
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
    --n_heads "${job_n_heads}"
    --d_model 512
    --d_ff "${d_ff}"
    --batch_size "${job_batch_size}"
    --learning_rate 0.0001
    --top_k "${top_k}"
    --train_epochs "${train_epochs}"
    --patience 3
    --num_workers 4
    --des Exp
    --itr 1
    --loss DistDF
    --distdf_alpha "${DISTDF_ALPHA}"
    --distdf_var_weight "${DISTDF_VAR_WEIGHT}"
    --distdf_mean_weight "${DISTDF_MEAN_WEIGHT}"
    --distdf_covariance_reg "${DISTDF_COVARIANCE_REG}"
    --distdf_joint_forecast "${DISTDF_JOINT_FORECAST}"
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
