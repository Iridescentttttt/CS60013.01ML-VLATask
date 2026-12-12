#!/usr/bin/env bash
# Train v6 OFT-lite on the v5 data recipe: continuous L1 + action chunk=8.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2

OPENVLA="/home/lizhenkai/anaconda3/envs/openvla/bin/python"

"$OPENVLA" scripts/finetune_openvla_oft.py
