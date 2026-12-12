#!/usr/bin/env bash
# Fresh OFT run with the same v6 dataset. More steps, and no early stop,
# because v6 stopped at step 850.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled

PY="/home/lizhenkai/anaconda3/envs/openvla/bin/python"

echo "train oft v22 $(date '+%F %T')"
"$PY" scripts/finetune_openvla_oft.py \
  --train-csv artifacts/openvla_bridge_split_v5/train_v6_only.csv \
  --val-csv artifacts/openvla_bridge_split_v5/val.csv \
  --output-dir checkpoints/openvla_bridge_oft_v22 \
  --merged-dir models/openvla-7b-bridge-oft-v22 \
  --log-path logs/openvla_bridge_oft_v22.jsonl \
  --max-steps 2000 \
  --grad-accumulation-steps 8 \
  --learning-rate 1e-4 \
  --head-lr 1e-4 \
  --warmup-steps 50 \
  --lora-rank 8 \
  --lora-alpha 16 \
  --chunk-size 8 \
  --val-interval 50 \
  --early-stop-patience 100000 \
  --gripper-pad 2 \
  --instruction-mix 0.5
echo "V22_DONE $(date '+%F %T')"
