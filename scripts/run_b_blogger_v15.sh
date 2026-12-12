#!/usr/bin/env bash
# v15 matches the blogger chart: bridge_orig, effective batch 16, lr 5e-4,
# LoRA r32 dropout 0, image aug, still frames kept. No second-stage finetune.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled

PY="/home/lizhenkai/anaconda3/envs/openvla/bin/python"
mkdir -p data/bridge_full
ln -sfn ../bridge_orig data/bridge_full/bridge_dataset

echo "train v15 blogger $(date '+%F %T')"
"$PY" scripts/finetune_openvla_blogger.py \
  --stage v15 \
  --max-steps 2000 \
  --grad-accumulation-steps 16 \
  --learning-rate 5e-4 \
  --lora-rank 32 \
  --val-interval 10
bash scripts/run_b_eval_v13.sh models/openvla-7b-bridge-lora-v15-loss v15_loss results/b_unified/v15_loss
bash scripts/run_b_eval_v13.sh models/openvla-7b-bridge-lora-v15-acc v15_acc results/b_unified/v15_acc

echo "V15_BLOGGER_DONE $(date '+%F %T')"
