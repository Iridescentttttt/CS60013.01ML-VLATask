#!/usr/bin/env bash
# Re-run even10 for v3-data + big-LoRA train-acc. GPU 1 / port 8002 by default
# so it can overlap with OFT eval on GPU 0.
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export TF_CPP_MIN_LOG_LEVEL=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

OPENVLA="/home/lizhenkai/anaconda3/envs/openvla/bin/python"
SIMPLER="/home/lizhenkai/anaconda3/envs/simpler_env/bin/python"
CONFIG="config/eval_states_vm_layouts_even10.json"
PORT="${PORT:-8002}"
MODEL="models/openvla-7b-bridge-lora-v3-biglora-trainacc"
LABEL="${LABEL:-v3_biglora_trainacc_rerun}"
OUT="final_results/${LABEL}"
SERVER_PID=""

stop_server() {
  if [[ -n "${SERVER_PID}" ]]; then
    kill "${SERVER_PID}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" >/dev/null 2>&1 || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT

rm -rf "${OUT}"
mkdir -p "${OUT}" logs
echo "rerun even10 ${LABEL} $(date '+%F %T') gpu=${CUDA_VISIBLE_DEVICES} port=${PORT}"
"$OPENVLA" scripts/serve_openvla.py --model "${MODEL}" --port "${PORT}" --device cuda:0 &
SERVER_PID=$!
ready=0
for _ in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${PORT}" >/dev/null; then
    ready=1
    break
  fi
  if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
    echo "server died" >&2
    exit 1
  fi
  sleep 2
done
[[ "${ready}" -eq 1 ]] || { echo "server not ready" >&2; exit 1; }

"$SIMPLER" scripts/evaluate_openvla_widowx.py \
  --server "http://127.0.0.1:${PORT}" \
  --episodes 10 \
  --model-label "${LABEL}" \
  --eval-config "${CONFIG}" \
  --output-dir "${OUT}" \
  --exec-horizon 1
stop_server

"$OPENVLA" - "${LABEL}" <<'PY'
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
echo "V3_BIGLORA_TRAINACC_RERUN_DONE $(date '+%F %T')"
