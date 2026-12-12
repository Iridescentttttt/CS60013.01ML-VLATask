#!/usr/bin/env bash
# B-class 10+10 on even Visual Matching layouts, dropping 2 and 4:
# 0,6,8,10,12,14,16,18,20,22
# Usage:
#   MODEL=models/openvla-7b-bridge-lora-v20-trainacc LABEL=v20_trainacc_even10 \
#     SERVE=scripts/serve_openvla.py bash scripts/run_b_eval_even10.sh
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

OPENVLA="/home/lizhenkai/anaconda3/envs/openvla/bin/python"
SIMPLER="/home/lizhenkai/anaconda3/envs/simpler_env/bin/python"
CONFIG="config/eval_states_vm_layouts_even10.json"
MODEL="${MODEL:?Set MODEL to the checkpoint directory}"
LABEL="${LABEL:?Set LABEL to the result folder name}"
SERVE="${SERVE:-scripts/serve_openvla.py}"
OUT="results/b_unified/${LABEL}"
SERVER_PID=""

stop_server() {
  if [[ -n "${SERVER_PID}" ]]; then
    kill "${SERVER_PID}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" >/dev/null 2>&1 || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT

echo "eval even10 ${LABEL} $(date '+%F %T')"
"$OPENVLA" "${SERVE}" --model "${MODEL}" --port 8000 &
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
  --model-label "${LABEL}" \
  --eval-config "${CONFIG}" \
  --output-dir "${OUT}" \
  --exec-horizon "${EXEC_HORIZON:-1}"
stop_server
echo "EVEN10_EVAL_DONE ${LABEL} $(date '+%F %T')"
