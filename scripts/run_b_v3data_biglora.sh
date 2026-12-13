#!/usr/bin/env bash
# Ablation: same v3 keyword data (drop still), but blogger-scale LoRA
# (all-linear, rank 32). No early stop. Keep final + best train-acc adapters.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled

OPENVLA="/home/lizhenkai/anaconda3/envs/openvla/bin/python"
OUT="checkpoints/openvla_bridge_lora_v3_biglora"
LOG="logs/openvla_bridge_lora_v3_biglora.jsonl"

echo "train v3-data + big LoRA $(date '+%F %T') gpu=${CUDA_VISIBLE_DEVICES}"
"$OPENVLA" scripts/finetune_openvla_bridge.py \
  --recipe v3 \
  --output-dir "$OUT" \
  --merged-dir models/openvla-7b-bridge-lora-v3-biglora \
  --log-path "$LOG" \
  --max-steps 1000 \
  --val-interval 50 \
  --early-stop-patience 0 \
  --lora-rank 32 \
  --lora-alpha 16 \
  --lora-targets all-linear \
  --learning-rate 1e-4 \
  --grad-accumulation-steps 8 \
  --save-train-acc \
  --save-final \
  --no-merge

echo "V3DATA_BIGLORA_DONE $(date '+%F %T')"
echo "adapters: $OUT/final_adapter and $OUT/best_train_acc_adapter"
echo "selection: $OUT/selection.json"
