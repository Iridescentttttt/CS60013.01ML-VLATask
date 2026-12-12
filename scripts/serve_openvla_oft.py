"""Serve OpenVLA-OFT-lite actions for the SimplerEnv client.

Each POST accepts one image plus optional prev_image and gripper.
The response is {"action": <first 7-DoF>, "chunk": [<K actions>]}.
v6 checkpoints ignore extras. v7 uses previous frame + gripper state.
"""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from oft_action_head import ActionChunkHead  # noqa: E402
from oft_forward import encode_image, encode_prompt, last_hidden  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
UNNORM_KEY = "bridge_orig"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "models" / "openvla-7b-bridge-oft-v6")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def unnormalize_action(normalized: np.ndarray, stats: dict) -> np.ndarray:
    mask = np.asarray(stats["mask"], dtype=bool)
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    scale = np.maximum(high - low, 1e-8)
    unnorm = 0.5 * (normalized + 1.0) * scale + low
    raw = np.clip(normalized, -1.0, 1.0)
    return np.where(mask, unnorm, raw)


def load_policy(model_dir: Path, device: str):
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        model_dir,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    oft_path = model_dir / "oft_config.json"
    if not oft_path.exists():
        raise FileNotFoundError(f"{oft_path} missing; this is not an OFT-lite checkpoint")
    oft = json.loads(oft_path.read_text())
    action_head = ActionChunkHead(
        oft["hidden_size"],
        oft["chunk_size"],
        oft.get("action_dim", 7),
        extra_dim=int(oft.get("extra_dim") or 0),
    ).to(device)
    state = torch.load(model_dir / "action_head.pt", map_location=device)
    action_head.load_state_dict(state)
    action_head.eval()
    stats = model.norm_stats[UNNORM_KEY]["action"]
    return processor, model, action_head, stats, oft


def decode_image(payload: dict, key: str, shape_key: str) -> np.ndarray | None:
    if key not in payload:
        return None
    image = np.frombuffer(base64.b64decode(payload[key]), dtype=np.uint8)
    return image.reshape(payload[shape_key])


def predict(
    processor,
    model,
    action_head,
    stats,
    oft: dict,
    image: np.ndarray,
    instruction: str,
    device: str,
    prev_image: np.ndarray | None,
    gripper: float,
) -> list[list[float]]:
    input_ids, attention_mask = encode_prompt(processor, instruction.lower(), device)
    pixel_now = encode_image(processor, Image.fromarray(image).convert("RGB"), device)
    pixel_prev = None
    if int(oft.get("history_frames") or 0) > 0:
        hist = prev_image if prev_image is not None else image
        pixel_prev = encode_image(processor, Image.fromarray(hist).convert("RGB"), device)
    extra = None
    if action_head.extra_dim:
        extra = torch.tensor([[float(gripper)]], device=device, dtype=torch.float32)
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = last_hidden(model, input_ids, attention_mask, pixel_now, pixel_prev).float()
        chunk = action_head(hidden, extra)[0].float().detach().cpu().numpy()
    chunk = np.clip(np.asarray(chunk, dtype=np.float64), -1.0, 1.0)
    return [unnormalize_action(step, stats).reshape(-1).tolist() for step in chunk]


def make_handler(processor, model, action_head, stats, oft, device: str):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                image = decode_image(payload, "image", "shape")
                prev_image = decode_image(payload, "prev_image", "prev_shape")
                gripper = float(payload.get("gripper", 1.0))
                chunk = predict(
                    processor,
                    model,
                    action_head,
                    stats,
                    oft,
                    image,
                    payload["instruction"],
                    device,
                    prev_image,
                    gripper,
                )
                body = json.dumps({"action": chunk[0], "chunk": chunk}).encode()
                self.send_response(200)
            except Exception as exc:
                print(f"predict failed: {exc}", flush=True)
                body = json.dumps({"error": str(exc)}).encode()
                self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    return Handler


def main() -> None:
    args = parse_args()
    print(f"loading OFT {args.model}", flush=True)
    processor, model, action_head, stats, oft = load_policy(args.model, args.device)
    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(processor, model, action_head, stats, oft, args.device),
    )
    print(f"openvla oft server http://{args.host}:{args.port} history={oft.get('history_frames', 0)} gripper={oft.get('use_gripper_state', False)}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
