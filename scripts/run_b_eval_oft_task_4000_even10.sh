#!/usr/bin/env bash
# even10 eval for OFT task-data 4000-step: loss / train-acc / final.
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
from collections import defaultdict
from pathlib import Path
label = sys.argv[1]
payload = json.loads(Path(f"final_results/{label}/summary.json").read_text())
by = defaultdict(lambda: [0, 0])
ok = []
for e in payload.get("episodes") or []:
    t = e.get("task", "?")
    by[t][1] += 1
    if e.get("success"):
        by[t][0] += 1
        ok.append((t, e.get("layout_id")))
spoon = by["widowx_spoon_on_towel"]
egg = by["widowx_put_eggplant_in_basket"]
score = 50 * (spoon[0] / max(spoon[1], 1) + egg[0] / max(egg[1], 1))
print(json.dumps({
    "model": label,
    "spoon": f"{spoon[0]}/{spoon[1]}",
    "eggplant": f"{egg[0]}/{egg[1]}",
    "avg": score,
    "ok": ok,
}, indent=2, ensure_ascii=False))
PY
}

eval_one() {
  local model="$1"
  local label="$2"
  local out="final_results/${label}"
  stop_server
  mkdir -p "${out}"
  echo "start ${label} $(date '+%F %T') model=${model} gpu=${CUDA_VISIBLE_DEVICES}"
  "$OPENVLA" scripts/serve_openvla_oft.py --model "${model}" --port "${PORT}" --device cuda:0 &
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
eval_one models/openvla-7b-bridge-oft-task-4000-trainacc oft_task4000_trainacc
eval_one models/openvla-7b-bridge-oft-task-4000-loss oft_task4000_loss
eval_one models/openvla-7b-bridge-oft-task-4000-final oft_task4000_final
echo "OFT_TASK4000_EVEN10_DONE $(date '+%F %T')"
