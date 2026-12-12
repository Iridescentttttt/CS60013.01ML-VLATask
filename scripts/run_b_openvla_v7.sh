#!/usr/bin/env bash
# Train v7 from v6 weights: same v5 data, plus previous frame and gripper state.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

OPENVLA="/home/lizhenkai/anaconda3/envs/openvla/bin/python"

"$OPENVLA" scripts/finetune_openvla_oft.py \
  --model models/openvla-7b-bridge-oft-v6 \
  --output-dir checkpoints/openvla_bridge_oft_v7 \
  --merged-dir models/openvla-7b-bridge-oft-v7 \
  --log-path logs/openvla_bridge_oft_v7.jsonl \
  --history-frames 1 \
  --use-gripper-state
