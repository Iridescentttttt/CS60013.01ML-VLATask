#!/usr/bin/env bash
# v21 continues from v17's best training-accuracy adapter on GPU 1.
# Data matches v20: task-related steps with still frames removed, plus sim successes.
# Accuracy is measured every 10 steps.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled

PY="/home/lizhenkai/anaconda3/envs/openvla/bin/python"
DEMOS="/home/lizhenkai/CS60013.01ML-VLATask/openvla/data/sim_success_demos"

echo "train v21 from v17 trainacc $(date '+%F %T')"
"$PY" scripts/finetune_openvla_blogger.py \
  --stage v21 \
  --init-adapter checkpoints/openvla_bridge_lora_v17/best_train_acc_adapter \
  --max-steps 1000 \
  --batch-size 4 \
  --grad-accumulation-steps 4 \
  --learning-rate 5e-4 \
  --lora-rank 32 \
  --val-interval 10 \
  --log-every 10 \
  --val-samples 32 \
  --extra-demos "$DEMOS/v3_successes.npz" \
  --extra-demos "$DEMOS/v6_successes.npz" \
  --extra-demos "$DEMOS/v17_trainacc_successes.npz"
echo "V21_DONE $(date '+%F %T')"
