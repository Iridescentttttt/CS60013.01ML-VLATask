#!/usr/bin/env bash
# v17 continues from v16's best action-accuracy adapter.
# Data is the task-related or object-related subset, still frames removed.
# Learning rate, batch, LoRA, image augmentation, and step count match v16.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled

PY="/home/lizhenkai/anaconda3/envs/openvla/bin/python"

echo "train v17 $(date '+%F %T')"
"$PY" scripts/finetune_openvla_blogger.py \
  --stage v17 \
  --init-adapter checkpoints/openvla_bridge_lora_v16/best_acc_adapter \
  --max-steps 2000 \
  --grad-accumulation-steps 16 \
  --learning-rate 5e-4 \
  --lora-rank 32 \
  --val-interval 10
bash scripts/run_b_eval_v13.sh models/openvla-7b-bridge-lora-v17-loss v17_loss results/b_unified/v17_loss
bash scripts/run_b_eval_v13.sh models/openvla-7b-bridge-lora-v17-acc v17_acc results/b_unified/v17_acc
bash scripts/run_b_eval_v13.sh models/openvla-7b-bridge-lora-v17-trainacc v17_trainacc results/b_unified/v17_trainacc
echo "V17_DONE $(date '+%F %T')"
