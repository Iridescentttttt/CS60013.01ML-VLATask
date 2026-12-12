#!/usr/bin/env bash
# Train with the v5 data recipe: placement skills + task-like clips + gripper-pad still frames.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2

OPENVLA="/home/lizhenkai/anaconda3/envs/openvla/bin/python"

"$OPENVLA" scripts/finetune_openvla_bridge.py --recipe v5
