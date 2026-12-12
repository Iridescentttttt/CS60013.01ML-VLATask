#!/usr/bin/env bash
# v13 only: full Bridge, still frames removed. v14 is not started.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled

PY="/home/lizhenkai/anaconda3/envs/openvla/bin/python"
mkdir -p data/bridge_full
ln -sfn ../bridge_orig data/bridge_full/bridge_dataset

echo "resume v13 $(date '+%F %T')"
"$PY" scripts/finetune_openvla_blogger.py \
  --stage v13 \
  --init-adapter checkpoints/openvla_bridge_lora_v13/final_adapter \
  --start-step 1200 \
  --max-steps 4000 \
  --val-interval 10
bash scripts/run_b_eval_v13.sh models/openvla-7b-bridge-lora-v13-loss v13_loss results/b_unified/v13_loss
bash scripts/run_b_eval_v13.sh models/openvla-7b-bridge-lora-v13-acc v13_acc results/b_unified/v13_acc

echo "V13_CONTINUE_DONE $(date '+%F %T')"
