#!/usr/bin/env bash
# Re-evaluate v6 weights with open-loop chunk execution (no retraining).
# Horizon 4 then 8, same formal seeds as Base/v3/v5/v6.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2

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

echo "eval v6 chunk $(date '+%F %T')"
"$OPENVLA" scripts/serve_openvla_oft.py --model models/openvla-7b-bridge-oft-v6 --port 8000 &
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
  --model-label v6_chunk4 \
  --eval-config "${CONFIG}" \
  --output-dir results/b_unified/v6_chunk4 \
  --exec-horizon 4

"$SIMPLER" scripts/evaluate_openvla_widowx.py \
  --episodes 10 \
  --model-label v6_chunk8 \
  --eval-config "${CONFIG}" \
  --output-dir results/b_unified/v6_chunk8 \
  --exec-horizon 8

stop_server
echo "V6_CHUNK_EVAL_DONE $(date '+%F %T')"
