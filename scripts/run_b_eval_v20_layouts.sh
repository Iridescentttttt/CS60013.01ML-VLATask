#!/usr/bin/env bash
# v20 train-acc on the 24 SimplerEnv visual-matching layouts.
# Every layout is kept. This does not replace results/b_unified/v20_trainacc.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

OPENVLA="/home/lizhenkai/anaconda3/envs/openvla/bin/python"
SIMPLER="/home/lizhenkai/anaconda3/envs/simpler_env/bin/python"
SERVER_PID=""

stop_server() {
  if [[ -n "${SERVER_PID}" ]]; then
    kill "${SERVER_PID}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" >/dev/null 2>&1 || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT

echo "eval v20_trainacc layouts $(date '+%F %T')"
"$OPENVLA" scripts/serve_openvla.py --model models/openvla-7b-bridge-lora-v20-trainacc --port 8000 &
SERVER_PID=$!
ready=0
for _ in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8000 >/dev/null; then
    ready=1
    break
  fi
  if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
    echo "server exited before becoming ready" >&2
    exit 1
  fi
  sleep 2
done
if [[ "${ready}" -ne 1 ]]; then
  echo "server failed to start" >&2
  exit 1
fi
"$SIMPLER" scripts/evaluate_openvla_widowx.py \
  --model-label v20_trainacc_layouts \
  --layouts 24 \
  --output-dir results/b_unified/v20_trainacc_layouts \
  --exec-horizon 1
stop_server
echo "V20_LAYOUT_EVAL_DONE $(date '+%F %T')"
