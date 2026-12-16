#!/usr/bin/env bash
set -e

########################################
# CONFIG
########################################

MAX_JOBS=2
AVAILABLE_GPUS=(5 6)
MAX_RETRIES=1
NUM_GPUS=${#AVAILABLE_GPUS[@]}

########################################
# SEMAPHORE
########################################

SEMAPHORE=/tmp/gs_semaphore_dlinear_all_datasets
mkfifo $SEMAPHORE
exec 9<>$SEMAPHORE
rm $SEMAPHORE

for ((i=0;i<${MAX_JOBS};i++)); do
  echo >&9
done

########################################
# FUNCTIONS
########################################

run_job() {
  local gpu_id=$1
  local cmd=$2
  local log_file=$3
  local model_id=$4
  local attempt=0

  while (( attempt <= MAX_RETRIES )); do
    echo "▶ [GPU $gpu_id][Try $((attempt+1))] $model_id"
    
    if eval "CUDA_VISIBLE_DEVICES=$gpu_id $cmd > \"$log_file\" 2>&1"; then
      echo "✅ [GPU $gpu_id] Success: $model_id"
      break
    else
      echo "❌ [GPU $gpu_id] Failed: $model_id (Attempt $((attempt+1)))"
      attempt=$((attempt + 1))
      if (( attempt > MAX_RETRIES )); then
        echo "$cmd" >> failures.txt
      fi
    fi
  done

  echo >&9
}

is_finished() {
  local log_file="$1"
  grep -Eq 'mse:[[:space:]]*[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?,[[:space:]]*mae:[[:space:]]*[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?' "$log_file"
}

calc_alpha() {
  local beta="$1"
  python - <<PY
b=float("${beta}")
a=1.0-b
print(f"{a:.6f}".rstrip('0').rstrip('.'))
PY
}

########################################
# SETTINGS
########################################

model_name=DLinear
seq_len=96

configs=(
  "ECL 96 6 0.5"
  "ECL 192 3 0.5"
  "ECL 336 3 0.5"
  "ECL 720 6 0.9"
  "ETTh1 96 48 0.8"
  "ETTh1 192 6 0.8"
  "ETTh1 336 6 1"
  "ETTh1 720 6 1"
  "ETTh2 96 3 0.9"
  "ETTh2 192 6 1"
  "ETTh2 336 6 0.9"
  "ETTh2 720 6 1"
  "ETTm1 96 6 0.9"
  "ETTm1 192 3 0.9"
  "ETTm1 336 3 0.9"
  "ETTm1 720 6 0.8"
  "ETTm2 96 6 0.9"
  "ETTm2 192 3 0.9"
  "ETTm2 336 6 0.9"
  "ETTm2 720 6 1"
  "Traffic 96 16 0.6"
  "Traffic 192 16 0.6"
  "Traffic 336 16 0.6"
  "Traffic 720 16 0.6"
  "Weather 96 6 0.5"
  "Weather 192 6 0.5"
  "Weather 336 3 0.7"
  "Weather 720 6 0.5"
)

mkdir -p logs

gpu_ptr=0

########################################
# MAIN LOOP
########################################

for config in "${configs[@]}"
do
  read -r dataset pred_len loss_patchlen beta_add_loss <<< "$config"
  # 1. Dataset-specific configuration
  case "${dataset}" in
    ETTh1)
      root_path="./dataset/ETT-small/"
      data_path="ETTh1.csv"
      data_name="ETTh1"
      enc_in=7
      ;;
    ETTh2)
      root_path="./dataset/ETT-small/"
      data_path="ETTh2.csv"
      data_name="ETTh2"
      enc_in=7
      ;;
    ETTm1)
      root_path="./dataset/ETT-small/"
      data_path="ETTm1.csv"
      data_name="ETTm1"
      enc_in=7
      ;;
    ETTm2)
      root_path="./dataset/ETT-small/"
      data_path="ETTm2.csv"
      data_name="ETTm2"
      enc_in=7
      ;;
    Weather)
      root_path="./dataset/weather/"
      data_path="weather.csv"
      data_name="custom"
      enc_in=21
      ;;
    ECL)
      root_path="./dataset/electricity/"
      data_path="electricity.csv"
      data_name="custom"
      enc_in=321
      ;;
    Traffic)
      root_path="./dataset/traffic/"
      data_path="traffic.csv"
      data_name="custom"
      enc_in=862
      ;;
  esac

  # 2. Prediction-length-specific hyperparameters
    # pred_len-specific hyperparameters 
    # (Note: You can move this into the dataset switch block if hyperparams vary by dataset)
    if [[ "$pred_len" == "96" ]]; then
      batch_size=32
      d_ff=2048
      d_model=512
      learning_rate=0.005
    elif [[ "$pred_len" == "192" ]]; then
      batch_size=64
      d_ff=2048
      d_model=512
      learning_rate=0.001
    elif [[ "$pred_len" == "336" ]]; then
      batch_size=32
      d_ff=2048
      d_model=512
      learning_rate=0.005
    else
      batch_size=64
      d_ff=2048
      d_model=512
      learning_rate=0.0001
    fi

    selected_extra_args=""
    if [[ "$dataset" == Traffic && "$pred_len" == 720 ]]; then
      learning_rate=0.001
      checkpoint_root="${RUN_ROOT:-../../runs/coloss/DLinear}/checkpoints"
      mkdir -p "${checkpoint_root}"
      selected_extra_args="--num_pairs 4096 --num_workers 4 --checkpoints \"${checkpoint_root}/\""
    elif [[ "$dataset" == Weather && "$pred_len" == 336 ]]; then
      learning_rate=0.0001
      batch_size=32
      checkpoint_root="${RUN_ROOT:-../../runs/coloss/DLinear}/checkpoints"
      mkdir -p "${checkpoint_root}"
      selected_extra_args="--num_pairs max --num_workers 4 --checkpoints \"${checkpoint_root}/\""
    fi

    # 3. Run the selected CoLoss configuration
        read -u9 # wait for an empty slot in semaphore

        alpha_add_loss=$(calc_alpha "${beta_add_loss}")

        model_id="${dataset}_${seq_len}_${pred_len}_coloss_patch${loss_patchlen}_b${beta_add_loss}"
        if [[ ( "$dataset" == Traffic && "$pred_len" == 720 ) || ( "$dataset" == Weather && "$pred_len" == 336 ) ]]; then
          model_id="${model_id}_lr${learning_rate}"
        fi
        log_file="logs/${model_name}_${model_id}.log"

        if [ -f "$log_file" ] && is_finished "$log_file"; then
          echo "⏭ Skip: $model_id"
          echo >&9 # release slot immediately
          continue
        fi

        gpu_id=${AVAILABLE_GPUS[$gpu_ptr]}
        gpu_ptr=$(( (gpu_ptr + 1) % NUM_GPUS ))

        cmd="python -u run.py \
          --task_name long_term_forecast \
          --is_training 1 \
          --root_path \"${root_path}\" \
          --data_path \"${data_path}\" \
          --model_id \"${model_id}\" \
          --model \"${model_name}\" \
          --data \"${data_name}\" \
          --features M \
          --seq_len ${seq_len} \
          --label_len 48 \
          --pred_len ${pred_len} \
          --e_layers 2 \
          --d_layers 1 \
          --factor 3 \
          --enc_in ${enc_in} \
          --dec_in ${enc_in} \
          --c_out ${enc_in} \
          --des Exp \
          --itr 1 \
          --batch_size ${batch_size} \
          --d_ff ${d_ff} \
          --d_model ${d_model} \
          --learning_rate ${learning_rate} \
          --add_loss coloss \
          --loss_patchlen ${loss_patchlen} \
          --alpha_add_loss ${alpha_add_loss} \
          --beta_add_loss ${beta_add_loss}"

        cmd="${cmd} ${selected_extra_args}"

        run_job $gpu_id "$cmd" "$log_file" "$model_id" &
done

########################################
# Wait for completion
########################################

wait
echo "🎉 All DLinear CoLoss best-configuration jobs for all datasets finished."
