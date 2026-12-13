#!/usr/bin/env bash
# Continuous OFT on v17/v20 task-related trajectories, 4000 steps, no early stop.
# Saves lowest val L1, highest train 256-bin acc, and the final step.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled

OPENVLA="/home/lizhenkai/anaconda3/envs/openvla/bin/python"
OUT="checkpoints/openvla_bridge_oft_task_4000"

echo "train OFT task-data 4000 $(date '+%F %T') gpu=${CUDA_VISIBLE_DEVICES}"
"$OPENVLA" scripts/finetune_openvla_oft.py \
  --output-dir "$OUT" \
  --merged-dir models/openvla-7b-bridge-oft-task-4000 \
  --log-path logs/openvla_bridge_oft_task_4000.jsonl \
  --max-steps 4000 \
  --val-interval 50 \
  --early-stop-patience 0 \
  --task-only \
  --lora-rank 8 \
  --chunk-size 8 \
  --learning-rate 1e-4 \
  --head-lr 1e-4 \
  --grad-accumulation-steps 8 \
  --save-train-acc \
  --save-final \
  --no-merge

echo "OFT_TASK_4000_DONE $(date '+%F %T')"
echo "adapters: $OUT/{best_adapter,best_train_acc_adapter,final_adapter}"
echo "selection: $OUT/selection.json"
