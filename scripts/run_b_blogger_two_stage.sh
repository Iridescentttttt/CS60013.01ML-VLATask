#!/usr/bin/env bash
# v11: blogger LoRA on the Bridge shards already downloaded.
# v12: continue v11 on the task-related v5 trajectories.
# Each stage is evaluated on the formal WidowX seeds before the next stage starts.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled

PY="/home/lizhenkai/anaconda3/envs/openvla/bin/python"

echo "snapshot $(date '+%F %T')"
"$PY" scripts/snapshot_downloaded_bridge.py

echo "train v11 $(date '+%F %T')"
"$PY" scripts/finetune_openvla_blogger.py --stage v11 --max-steps 1200
bash scripts/run_b_eval_v11.sh

echo "train v12 $(date '+%F %T')"
"$PY" scripts/finetune_openvla_blogger.py --stage v12 --max-steps 800
bash scripts/run_b_eval_v12.sh

echo "BLOGGER_TWO_STAGE_DONE $(date '+%F %T')"
