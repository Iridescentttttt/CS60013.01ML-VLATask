"""Replay the successful v17-trainacc eval seeds and save image/action pairs."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("DISPLAY", "")
os.environ.setdefault(
    "VK_ICD_FILENAMES",
    str(Path(__file__).resolve().parents[1] / "config" / "nvidia_icd.json"),
)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

from evaluate_openvla_widowx import bridge_action_to_widowx, query_chunk, resize_for_openvla

REPO_ROOT = Path(__file__).resolve().parents[1]
SUCCESSES = {
    "widowx_spoon_on_towel": (1114,),
    "widowx_put_eggplant_in_basket": (2214, 2216),
}


def record_one(env, server: str, seed: int) -> tuple[list, list, str, bool]:
    obs, _info = env.reset(seed=seed)
    instruction = env.get_language_instruction()
    image = get_image_from_maniskill2_obs_dict(env, obs)
    images = []
    actions = []
    success = False
    max_steps = env.spec.max_episode_steps if hasattr(env, "spec") else 60
    prev = None
    gripper = 1.0
    while len(actions) < max_steps:
        model_image = resize_for_openvla(image, 256)
        chunk = query_chunk(server, model_image, instruction, prev, gripper)
        prev = model_image
        raw = np.asarray(chunk[0], dtype=np.float32)
        images.append(model_image)
        actions.append(raw)
        gripper = float(raw[6])
        obs, _reward, success, truncated, _info = env.step(bridge_action_to_widowx(raw))
        image = get_image_from_maniskill2_obs_dict(env, obs)
        if success or truncated:
            break
    return images, actions, instruction, bool(success)


def main() -> None:
    import sys
    server = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    out = REPO_ROOT / "data" / "sim_success_v17" / "demos.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    images = []
    actions = []
    instructions = []
    kept = []
    for task, seeds in SUCCESSES.items():
        env = simpler_env.make(task, max_episode_steps=60, control_freq=5)
        for seed in seeds:
            success = False
            frames, acts, instruction = [], [], ""
            for attempt in range(1, 9):
                frames, acts, instruction, success = record_one(env, server, seed)
                print(
                    f"{task} seed {seed} attempt {attempt} success {success} steps {len(acts)}",
                    flush=True,
                )
                if success:
                    break
            if not success:
                continue
            images.extend(frames)
            actions.extend(acts)
            instructions.extend([instruction] * len(acts))
            kept.append(f"{task}:{seed}:{len(acts)}")
        env.close()
    if not images:
        raise SystemExit("no successful demos recorded")
    np.savez_compressed(
        out,
        images=np.stack(images).astype(np.uint8),
        actions=np.stack(actions).astype(np.float32),
        instructions=np.asarray(instructions),
        kept=np.asarray(kept),
    )
    print(f"saved {len(actions)} steps to {out}", flush=True)


if __name__ == "__main__":
    main()
