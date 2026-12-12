#!/usr/bin/env bash
# Evaluate the training-story shortlist on even10 layouts.
# Writes each model to final_results/<label>/ and refreshes the summary table.
# GPU 0 is left for v23. Default device is GPU 1.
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
PORT="${PORT:-8001}"
FINAL="final_results"
SERVER_PID=""

stop_server() {
  if [[ -n "${SERVER_PID}" ]]; then
    kill "${SERVER_PID}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" >/dev/null 2>&1 || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT

summarize() {
  "$OPENVLA" scripts/summarize_final_even10.py
}

copy_v20() {
  local src="results/b_unified/v20_trainacc_even10"
  local dst="${FINAL}/v20_trainacc"
  mkdir -p "${dst}"
  if [[ -f "${dst}/summary.json" ]]; then
    echo "keep existing ${dst}"
    return 0
  fi
  if [[ ! -f "${src}/summary.json" ]]; then
    echo "missing ${src}; will evaluate v20 instead" >&2
    return 1
  fi
  cp -a "${src}/." "${dst}/"
  "$OPENVLA" - << 'PY'
import json
from pathlib import Path
root = Path("final_results/v20_trainacc")
payload = json.loads((root / "summary.json").read_text())
payload["summary"]["model"] = "v20_trainacc"
payload["summary"]["eval_config"] = "config/eval_states_vm_layouts_even10.json"
payload["summary"]["source"] = "copied from results/b_unified/v20_trainacc_even10; same even10 layouts, not re-simulated"
for rec in payload.get("episodes") or []:
    rec["model"] = "v20_trainacc"
    video = Path(rec.get("video") or "")
    rec["video"] = str(root / video.name)
(root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
print("copied v20_trainacc even10 into final_results")
PY
}

eval_one() {
  local model="$1"
  local label="$2"
  local serve="$3"
  local out="${FINAL}/${label}"
  if [[ -f "${out}/summary.json" ]]; then
    local episodes
    episodes="$("$OPENVLA" -c "import json,sys; print(json.load(open(sys.argv[1]))['summary']['episodes'])" "${out}/summary.json")"
    if [[ "${episodes}" == "20" ]]; then
      echo "skip ${label}: already 20 episodes"
      return 0
    fi
  fi
  stop_server
  mkdir -p "${out}"
  echo "start ${label} $(date '+%F %T') model=${model} gpu=${CUDA_VISIBLE_DEVICES}"
  "$OPENVLA" "${serve}" --model "${model}" --port "${PORT}" --device cuda:0 &
  SERVER_PID=$!
  local ready=0
  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${PORT}" >/dev/null; then
      ready=1
      break
    fi
    if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
      echo "server exited before becoming ready for ${label}" >&2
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
  summarize
}

mkdir -p "${FINAL}" logs
cp -f "${CONFIG}" "${FINAL}/eval_states_vm_layouts_even10.json"
copy_v20 || true
summarize

eval_one models/openvla-7b base scripts/serve_openvla.py
eval_one models/openvla-7b-bridge-lora v1 scripts/serve_openvla.py
eval_one models/openvla-7b-bridge-lora-v3 v3 scripts/serve_openvla.py
eval_one models/openvla-7b-bridge-lora-v4 v4 scripts/serve_openvla.py
eval_one models/openvla-7b-bridge-lora-v5 v5 scripts/serve_openvla.py
eval_one models/openvla-7b-bridge-oft-v6 v6 scripts/serve_openvla_oft.py
eval_one models/openvla-7b-bridge-lora-v15-acc v15_acc scripts/serve_openvla.py
eval_one models/openvla-7b-bridge-lora-v18-trainacc v18_trainacc scripts/serve_openvla.py
eval_one models/openvla-7b-bridge-lora-v20-trainacc v20_trainacc scripts/serve_openvla.py

stop_server
summarize
echo "FINAL_EVEN10_DONE $(date '+%F %T')"
