#!/usr/bin/env bash
# After v15 finishes, continue from its final adapter on task-related
# trajectories with still frames removed. Learning rate, batch, LoRA, image
# augmentation, step count, and validation logging stay the same as v15.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled

PY="/home/lizhenkai/anaconda3/envs/openvla/bin/python"
ADAPTER="checkpoints/openvla_bridge_lora_v15/final_adapter"

echo "wait for v15 $(date '+%F %T')"
while pgrep -f 'run_b_blogger_v15.sh|finetune_openvla_blogger.py|serve_openvla.py|evaluate_openvla_widowx.py' >/dev/null; do
  sleep 30
done
if [[ ! -f "${ADAPTER}/adapter_config.json" ]]; then
  echo "v15 adapter missing: ${ADAPTER}" >&2
  exit 1
fi

echo "train v16 $(date '+%F %T')"
"$PY" scripts/finetune_openvla_blogger.py \
  --stage v16 \
  --init-adapter "${ADAPTER}" \
  --max-steps 2000 \
  --grad-accumulation-steps 16 \
  --learning-rate 5e-4 \
  --lora-rank 32 \
  --val-interval 10
bash scripts/run_b_eval_v13.sh models/openvla-7b-bridge-lora-v16-loss v16_loss results/b_unified/v16_loss
bash scripts/run_b_eval_v13.sh models/openvla-7b-bridge-lora-v16-acc v16_acc results/b_unified/v16_acc

echo "V16_STILL_TASK_DONE $(date '+%F %T')"
