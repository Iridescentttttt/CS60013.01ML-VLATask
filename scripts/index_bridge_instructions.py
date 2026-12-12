"""Write one instruction row per trajectory in a local Bridge RLDS folder."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import tensorflow as tf

try:
    tf.config.set_visible_devices([], "GPU")
except RuntimeError:
    pass

import tensorflow_datasets as tfds

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.bridge_task_match import annotate, normalize_instruction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", default="train", choices=("train", "val"))
    parser.add_argument("--source", required=True, help="course_subset, keyword_extra, or task_hits")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def to_text(value) -> str:
    item = np.asarray(value).reshape(-1)[0]
    return item.decode("utf-8") if isinstance(item, bytes) else str(item)


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    builder = tfds.builder("bridge_dataset", data_dir=str(args.data_dir))
    dataset = builder.as_dataset(split=args.split, shuffle_files=False)
    rows = []
    for episode_index, episode in enumerate(tfds.as_numpy(dataset)):
        steps = list(episode["steps"])
        if not steps:
            continue
        instruction = to_text(steps[0]["language_instruction"])
        labels = annotate(instruction)
        rows.append({
            "source": args.source,
            "split": args.split,
            "episode_index": episode_index,
            "instruction": normalize_instruction(instruction),
            "steps": len(steps),
            **labels,
        })
        if (episode_index + 1) % 50 == 0:
            print(f"{args.source} {args.split} indexed {episode_index + 1}", flush=True)

    fieldnames = [
        "source",
        "split",
        "episode_index",
        "category",
        "match_level",
        "weight",
        "instruction",
        "canonical_instruction",
        "steps",
    ]
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["match_level"]] = counts.get(row["match_level"], 0) + 1
    summary = {
        "source": args.source,
        "split": args.split,
        "trajectories": len(rows),
        "steps": sum(row["steps"] for row in rows),
        "match_level": counts,
        "output": str(args.output),
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
