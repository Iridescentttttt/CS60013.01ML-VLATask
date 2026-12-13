#!/usr/bin/env bash
# even10 eval for v3-data + big-LoRA ablation (train-acc and final).
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

OPENVLA="/home/lizhenkai/anaconda3/envs/openvla/bin/python"
SIMPLER="/home/lizhenkai/anaconda3/envs/simpler_env/bin/python"
CONFIG="config/eval_states_vm_layouts_even10.json"
PORT="${PORT:-8000}"
SERVER_PID=""

stop_server() {
  if [[ -n "${SERVER_PID}" ]]; then
    kill "${SERVER_PID}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" >/dev/null 2>&1 || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT

print_summary() {
  local label="$1"
  "$OPENVLA" - "$label" <<'PY'
import json, sys
from pathlib import Path
label = sys.argv[1]
payload = json.loads(Path(f"final_results/{label}/summary.json").read_text())
s = payload["summary"]
print(json.dumps({k: s.get(k) for k in ["model", "successes", "episodes", "by_task", "b_simpler_score"]}, indent=2, ensure_ascii=False))
PY
}

eval_one() {
  local model="$1"
  local label="$2"
  local out="final_results/${label}"
  stop_server
  mkdir -p "${out}"
  echo "start ${label} $(date '+%F %T') model=${model} gpu=${CUDA_VISIBLE_DEVICES}"
  "$OPENVLA" scripts/serve_openvla.py --model "${model}" --port "${PORT}" --device cuda:0 &
  SERVER_PID=$!
  local ready=0
  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${PORT}" >/dev/null; then
      ready=1
      break
    fi
    if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
      echo "server exited before ready for ${label}" >&2
      return 1
    fi
    sleep 2
  done
  if [[ "${ready}" -ne 1 ]]; then
    echo "server failed to start for ${label}" >&2
    return 1
  fi
  "$SIMPLER" scripts/evaluate_openvla_widowx.py \
    --server "http://127.0.0.1:${PORT}" \
    --episodes 10 \
    --model-label "${label}" \
    --eval-config "${CONFIG}" \
    --output-dir "${out}" \
    --exec-horizon 1
  stop_server
  echo "done ${label} $(date '+%F %T')"
  print_summary "${label}"
}

mkdir -p logs final_results
eval_one models/openvla-7b-bridge-lora-v3-biglora-trainacc v3_biglora_trainacc
eval_one models/openvla-7b-bridge-lora-v3-biglora-final v3_biglora_final
echo "V3_BIGLORA_EVEN10_DONE $(date '+%F %T')"
