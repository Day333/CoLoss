#!/usr/bin/env bash
set -e

GPU_ID=${GPU_ID:-0}
configs=(
  "96 6 0.5 0.5"
  "192 6 0.5 0.4"
  "336 6 0.5 0.4"
  "720 6 0.5 0.4"
)

for config in "${configs[@]}"; do
  read -r pred_len patchlen beta dropout <<< "$config"
  alpha=$(awk "BEGIN {print 1.0 - $beta}")
  CUDA_VISIBLE_DEVICES=$GPU_ID python -u run.py \
    --task_name long_term_forecast --is_training 1 \
    --root_path ./data --data_path electricity.csv \
    --model_id "ECL_96_${pred_len}_fcv_patch${patchlen}_b${beta}" \
    --model TimeFilter --data custom --features M \
    --seq_len 96 --label_len 48 --pred_len "$pred_len" \
    --e_layers 2 --d_layers 1 --factor 3 \
    --enc_in 321 --dec_in 321 --c_out 321 --patch_len 32 \
    --des Exp --learning_rate 0.001 --batch_size 16 \
    --train_epochs 15 --d_model 512 --d_ff 512 --dropout "$dropout" \
    --random_seed 2024 --itr 1 --add_loss coloss \
    --loss_patchlen "$patchlen" --alpha_add_loss "$alpha" --beta_add_loss "$beta"
done
