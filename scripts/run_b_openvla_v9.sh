#!/usr/bin/env bash
# v9: OFT-lite (same recipe as v6) on v5 + remote task_hits (431 trajectories).
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

OPENVLA="/home/lizhenkai/anaconda3/envs/openvla/bin/python"

"$OPENVLA" scripts/finetune_openvla_oft.py \
  --output-dir checkpoints/openvla_bridge_oft_v9 \
  --merged-dir models/openvla-7b-bridge-oft-v9 \
  --log-path logs/openvla_bridge_oft_v9.jsonl