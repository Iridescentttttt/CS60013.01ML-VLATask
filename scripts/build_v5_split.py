"""Assemble the v5 training lists from local (and later remote) instruction CSVs.

v5 keeps v3's keyword trajectories, adds the discarded placement skill demos,
drops extra-keyword clips that are only spatially related, and tags each row
with a match_level / sampling weight.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.bridge_task_match import annotate, keep_for_training, normalize_instruction

REPO_ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "artifacts" / "openvla_bridge_split_v5")
    parser.add_argument(
        "--course-train",
        type=Path,
        default=REPO_ROOT / "artifacts" / "openvla_bridge_split" / "train.csv",
    )
    parser.add_argument(
        "--course-val",
        type=Path,
        default=REPO_ROOT / "artifacts" / "openvla_bridge_split" / "test.csv",
    )
    parser.add_argument(
        "--extra-full",
        type=Path,
        default=REPO_ROOT / "artifacts" / "data_report" / "extra_full_manifest.csv",
    )
    parser.add_argument(
        "--extra-keywords",
        type=Path,
        default=REPO_ROOT / "artifacts" / "openvla_bridge_split" / "train_extra_keywords.csv",
    )
    parser.add_argument(
        "--remote-hits",
        type=Path,
        default=REPO_ROOT / "artifacts" / "openvla_bridge_split_v5" / "remote_hits.csv",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def labeled_rows(raw_rows: list[dict], source: str, split: str) -> list[dict]:
    labeled = []
    for row in raw_rows:
        instruction = normalize_instruction(row.get("instruction") or "")
        labels = annotate(instruction)
        if not keep_for_training(labels["match_level"]):
            continue
        labeled.append({
            "source": source,
            "split": split,
            "episode_index": int(row["episode_index"]),
            "instruction": instruction,
            "steps": int(row["steps"]),
            **labels,
        })
    return labeled


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in FIELDS})


def summarize(name: str, rows: list[dict]) -> dict:
    levels = Counter(row["match_level"] for row in rows)
    return {
        "trajectories": len(rows),
        "steps": sum(int(row["steps"]) for row in rows),
        "match_level": dict(levels),
        "exact_t1": levels["exact_t1"],
        "exact_t2": levels["exact_t2"],
        "near_t1": levels["near_t1"],
        "near_t2": levels["near_t2"],
    }


def main() -> None:
    args = parse_args()
    train_rows = labeled_rows(read_csv(args.course_train), "course_subset", "train")
    val_rows = labeled_rows(read_csv(args.course_val), "course_subset", "val")

    extra_raw = read_csv(args.extra_full) or read_csv(args.extra_keywords)
    extra_source = "keyword_extra"
    extra_rows = labeled_rows(extra_raw, extra_source, "train")
    train_rows.extend(extra_rows)

    remote_rows = labeled_rows(read_csv(args.remote_hits), "task_hits", "train")
    train_rows.extend(remote_rows)

    write_csv(args.output_dir / "train.csv", train_rows)
    write_csv(args.output_dir / "val.csv", val_rows)

    summary = {
        "train": summarize("train", train_rows),
        "val": summarize("val", val_rows),
        "sources": {
            "course_train_placement": len(read_csv(args.course_train)),
            "course_val_placement": len(read_csv(args.course_val)),
            "extra_input_rows": len(extra_raw),
            "extra_kept": len(extra_rows),
            "remote_hits": len(remote_rows),
            "extra_manifest": str(args.extra_full if args.extra_full.exists() else args.extra_keywords),
        },
        "success_check": {
            "has_eggplant_basket": summarize("train", train_rows)["exact_t2"] > 0,
            "spoon_towel_at_least_22": (
                summarize("train", train_rows)["exact_t1"] + summarize("train", train_rows)["near_t1"]
            )
            >= 22,
        },
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
