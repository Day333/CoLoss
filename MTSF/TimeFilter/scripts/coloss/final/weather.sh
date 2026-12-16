#!/usr/bin/env bash
set -e

GPU_ID=${GPU_ID:-0}
configs=(
  "96 6 1"
  "192 6 1"
  "336 6 1"
  "720 6 1"
)

for config in "${configs[@]}"; do
  read -r pred_len patchlen beta <<< "$config"
  alpha=$(awk "BEGIN {print 1.0 - $beta}")
  CUDA_VISIBLE_DEVICES=$GPU_ID python -u run.py \
    --task_name long_term_forecast --is_training 1 \
    --root_path ./data --data_path weather.csv \
    --model_id "weather_96_${pred_len}_fcv_patch${patchlen}_b${beta}" \
    --model TimeFilter --data custom --features M \
    --seq_len 96 --label_len 48 --pred_len "$pred_len" \
    --e_layers 2 --d_layers 1 --factor 3 \
    --enc_in 21 --dec_in 21 --c_out 21 --patch_len 48 \
    --des Exp --d_model 128 --d_ff 256 --dropout 0.3 \
    --learning_rate 0.0005 --batch_size 32 --random_seed 2024 \
    --itr 1 --add_loss coloss --loss_patchlen "$patchlen" \
    --alpha_add_loss "$alpha" --beta_add_loss "$beta"
done
