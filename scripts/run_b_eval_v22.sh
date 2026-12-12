#!/usr/bin/env bash
# Evaluate the merged v22 OFT checkpoint on the formal WidowX seeds.
# Chunk length is 8; execution is the first action only, matching oft_config.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

OPENVLA="/home/lizhenkai/anaconda3/envs/openvla/bin/python"
SIMPLER="/home/lizhenkai/anaconda3/envs/simpler_env/bin/python"
CONFIG="config/eval_states_b_formal.json"
SERVER_PID=""

stop_server() {
  if [[ -n "${SERVER_PID}" ]]; then
    kill "${SERVER_PID}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" >/dev/null 2>&1 || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT

echo "eval v22 $(date '+%F %T')"
"$OPENVLA" scripts/serve_openvla_oft.py --model models/openvla-7b-bridge-oft-v22 --port 8000 &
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
  --episodes 10 \
  --model-label v22 \
  --eval-config "${CONFIG}" \
  --output-dir results/b_unified/v22 \
  --exec-horizon 1
stop_server
echo "V22_EVAL_DONE $(date '+%F %T')"
