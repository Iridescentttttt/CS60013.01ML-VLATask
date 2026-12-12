#!/usr/bin/env bash
# Formal WidowX eval for v14: v13 continued on task-related trajectories, still frames removed.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2

OPENVLA="/home/lizhenkai/anaconda3/envs/openvla/bin/python"
SIMPLER="/home/lizhenkai/anaconda3/envs/simpler_env/bin/python"
CONFIG="config/eval_states_b_formal.json"
MODEL="${1:-models/openvla-7b-bridge-lora-v14-loss}"
LABEL="${2:-v14_loss}"
OUT="${3:-results/b_unified/v14_loss}"
SERVER_PID=""

stop_server() {
  if [[ -n "${SERVER_PID}" ]]; then
    kill "${SERVER_PID}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" >/dev/null 2>&1 || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT

echo "eval ${LABEL} $(date '+%F %T')"
"$OPENVLA" scripts/serve_openvla.py --model "${MODEL}" --port 8000 &
SERVER_PID=$!
ready=0
for _ in $(seq 1 180); do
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
  --model-label "${LABEL}" \
  --eval-config "${CONFIG}" \
  --output-dir "${OUT}" \
  --server http://127.0.0.1:8000
stop_server
echo "V14_EVAL_DONE ${LABEL} $(date '+%F %T')"
