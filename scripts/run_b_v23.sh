#!/usr/bin/env bash
# Continue from v20's best training-accuracy adapter for 3000 more steps.
# Same task-related data with still frames removed, plus saved sim successes.
# No validation. Keep only the last step and the highest train-accuracy adapter.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled

PY="/home/lizhenkai/anaconda3/envs/openvla/bin/python"
DEMOS="/home/lizhenkai/CS60013.01ML-VLATask/openvla/data/sim_success_demos"

echo "train v23 from v20 trainacc $(date '+%F %T')"
"$PY" scripts/finetune_openvla_blogger.py \
  --stage v23 \
  --init-adapter checkpoints/openvla_bridge_lora_v20/best_train_acc_adapter \
  --max-steps 3000 \
  --batch-size 4 \
  --grad-accumulation-steps 4 \
  --learning-rate 5e-4 \
  --lora-rank 32 \
  --seed 43 \
  --log-every 10 \
  --val-samples 0 \
  --extra-demos "$DEMOS/v3_successes.npz" \
  --extra-demos "$DEMOS/v6_successes.npz" \
  --extra-demos "$DEMOS/v17_trainacc_successes.npz"
echo "V23_DONE $(date '+%F %T')"
