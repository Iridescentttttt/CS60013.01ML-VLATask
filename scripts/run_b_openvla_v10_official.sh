#!/usr/bin/env bash
# v10: CSDN / OpenVLA README style LoRA (rank 32, lr 5e-4, image_aug, all-linear).
# Data: v5 train/val CSV (all listed trajectories), no task re-weighting / instruction mix.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

OPENVLA="/home/lizhenkai/anaconda3/envs/openvla/bin/python"

"$OPENVLA" scripts/finetune_openvla_bridge.py \
  --recipe official \
  --max-steps 1200 \
  --grad-accumulation-steps 4 \
  --val-interval 50 \
  --early-stop-patience 10 \
  --early-stop-delta 0.005 \
  --lora-rank 32 \
  --lora-alpha 16 \
  --learning-rate 5e-4 \
  --lora-targets all-linear \
  --image-aug