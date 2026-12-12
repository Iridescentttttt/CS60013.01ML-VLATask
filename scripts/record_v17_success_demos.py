"""Keep rolling both WidowX tasks over seeds and object layouts until successes exist."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_openvla_widowx import (
    bridge_action_to_widowx,
    get_image_from_maniskill2_obs_dict,
    query_chunk,
    resize_for_openvla,
)
import simpler_env

REPO_ROOT = Path(__file__).resolve().parents[1]
# Spoon: 12 xy pairs x 2 orientations. Eggplant: 8 xy positions x 3 orientations.
TASKS = (
    {"task": "widowx_spoon_on_towel", "layouts": 24, "seeds": list(range(1100, 1160))},
    {"task": "widowx_put_eggplant_in_basket", "layouts": 24, "seeds": list(range(2200, 2260))},
)
TARGET_PER_TASK = int(os.environ.get("DEMO_TARGET", "20"))
MAX_STEPS = int(os.environ.get("DEMO_MAX_STEPS", "60"))
# Spoon layouts alternate two yaws. Odd episode ids are the +90 degree yaw.
LAYOUT_MODE = os.environ.get("DEMO_LAYOUT", "")
REQUIRE_ROTATION = os.environ.get("DEMO_REQUIRE_ROTATION", "") == "1"
_only = os.environ.get("DEMO_TASK", "")
if _only == "eggplant":
    TASKS = tuple(item for item in TASKS if "eggplant" in item["task"])
elif _only == "spoon":
    TASKS = tuple(item for item in TASKS if "spoon" in item["task"])


def query_with_retry(image: np.ndarray, instruction: str):
    last_error = None
    for attempt in range(1, 6):
        try:
            return query_chunk(os.environ.get("OPEN_VLA_SERVER", "http://127.0.0.1:8001"), image, instruction)
        except requests.HTTPError as exc:
            last_error = exc
            print(json.dumps({"server_retry": attempt, "error": str(exc)}), flush=True)
            time.sleep(2)
    raise last_error


def rollout(task: str, seed: int, episode_id: int):
    env = simpler_env.make(task, max_episode_steps=MAX_STEPS, control_freq=5)
    obs, info = env.reset(
        seed=seed,
        options={"obj_init_options": {"episode_id": int(episode_id)}},
    )
    instruction = env.get_language_instruction()
    image = get_image_from_maniskill2_obs_dict(env, obs)
    ep_images = []
    ep_actions = []
    success = False
    steps = 0
    while steps < MAX_STEPS:
        model_image = resize_for_openvla(image, 256)
        chunk = query_with_retry(model_image, instruction)
        raw = np.asarray(chunk[0], dtype=np.float32)
        ep_images.append(model_image)
        ep_actions.append(raw)
        obs, _reward, success, truncated, _info = env.step(bridge_action_to_widowx(raw))
        image = get_image_from_maniskill2_obs_dict(env, obs)
        steps += 1
        if success or truncated:
            break
    env.close()
    return bool(success), ep_images, ep_actions, instruction, info.get("episode_id", episode_id)


def rotation_stats(ep_actions: list) -> tuple[float, float]:
    if not ep_actions:
        return 0.0, 0.0
    actions = np.stack(ep_actions)
    yaw = float(np.abs(actions[:, 5]).sum())
    max_rot = float(np.abs(actions[:, 3:6]).max())
    return yaw, max_rot


def save_partial(out: Path, images: list, actions: list, instructions: list, kept: list) -> None:
    np.savez_compressed(
        out,
        images=np.stack(images).astype(np.uint8),
        actions=np.stack(actions).astype(np.float32),
        instructions=np.asarray(instructions),
    )
    out.with_suffix(".json").write_text(json.dumps({"kept": kept, "frames": len(images)}, indent=2) + "\n")


def main() -> None:
    out = Path(os.environ.get(
        "DEMO_OUT",
        str(REPO_ROOT / "data" / "sim_success_demos" / "v17_trainacc_successes.npz"),
    ))
    out.parent.mkdir(parents=True, exist_ok=True)
    images: list = []
    actions: list = []
    instructions: list = []
    kept: list = []
    counts = {item["task"]: 0 for item in TASKS}
    if out.exists():
        previous = np.load(out, allow_pickle=True)
        images = list(previous["images"])
        actions = list(previous["actions"])
        instructions = list(previous["instructions"])
        kept = json.loads(out.with_suffix(".json").read_text())["kept"]
        for item in kept:
            if item["task"] in counts:
                counts[item["task"]] += 1
        print(json.dumps({"resumed": counts, "frames": len(images)}), flush=True)
    index = 0
    while min(counts.values()) < TARGET_PER_TASK:
        spec = TASKS[index % len(TASKS)]
        index += 1
        task = spec["task"]
        if counts[task] >= TARGET_PER_TASK:
            continue
        slot = counts[task] + index
        seed = spec["seeds"][slot % len(spec["seeds"])]
        if LAYOUT_MODE == "horizontal":
            odds = [layout for layout in range(spec["layouts"]) if layout % 2 == 1]
            episode_id = odds[slot % len(odds)]
        else:
            episode_id = slot % spec["layouts"]
        success, ep_images, ep_actions, instruction, used_id = rollout(task, seed, episode_id)
        yaw, max_rot = rotation_stats(ep_actions)
        rotated = yaw > 0.3 or max_rot > 0.08
        print(json.dumps({
            "task": task,
            "seed": seed,
            "episode_id": int(used_id),
            "success": success,
            "rotated": rotated,
            "yaw": round(yaw, 3),
            "steps": len(ep_actions),
            "counts": counts,
        }), flush=True)
        if not success:
            continue
        if REQUIRE_ROTATION and not rotated:
            continue
        images.extend(ep_images)
        actions.extend(ep_actions)
        instructions.extend([instruction] * len(ep_images))
        counts[task] += 1
        kept.append({
            "task": task,
            "seed": seed,
            "episode_id": int(used_id),
            "steps": len(ep_images),
            "instruction": instruction,
        })
        save_partial(out, images, actions, instructions, kept)
        print(json.dumps({"saved": len(kept), "counts": counts, "frames": len(images)}), flush=True)
    print(json.dumps({"output": str(out), "frames": len(images), "kept": kept}), flush=True)


if __name__ == "__main__":
    main()
