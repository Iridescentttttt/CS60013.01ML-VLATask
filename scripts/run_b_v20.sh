#!/usr/bin/env bash
# v20 continues from v18's best training-accuracy adapter.
# Data is the task-related subset with still frames removed, plus saved sim successes.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled

PY="/home/lizhenkai/anaconda3/envs/openvla/bin/python"
DEMOS="/home/lizhenkai/CS60013.01ML-VLATask/openvla/data/sim_success_demos"

echo "train v20 from v18 trainacc $(date '+%F %T')"
"$PY" scripts/finetune_openvla_blogger.py \
  --stage v20 \
  --init-adapter checkpoints/openvla_bridge_lora_v18/best_train_acc_adapter \
  --max-steps 3000 \
  --batch-size 4 \
  --grad-accumulation-steps 4 \
  --learning-rate 5e-4 \
  --lora-rank 32 \
  --val-interval 50 \
  --log-every 10 \
  --val-samples 32 \
  --extra-demos "$DEMOS/v3_successes.npz" \
  --extra-demos "$DEMOS/v6_successes.npz" \
  --extra-demos "$DEMOS/v17_trainacc_successes.npz"
echo "V20_DONE $(date '+%F %T')"
