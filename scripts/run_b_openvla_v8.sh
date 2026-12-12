#!/usr/bin/env bash
# Train v8 from v6: same data, gripper state only (no history frame). One unified policy.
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
  --output-dir checkpoints/openvla_bridge_oft_v8 \
  --merged-dir models/openvla-7b-bridge-oft-v8 \
  --log-path logs/openvla_bridge_oft_v8.jsonl \
  --history-frames 0 \
  --use-gripper-state
