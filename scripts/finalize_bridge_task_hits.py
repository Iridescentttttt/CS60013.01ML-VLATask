"""Finalize scanned Bridge task-hit shards and build remote_hits.csv for v5 split.

After `scan_remaining_bridge_shards.py`:
  - Renames `*-of-pending` shards to contiguous local names
  - Writes dataset_info.json + subset_manifest.json under task_hits
  - Converts per-shard episode indices in scan_shard_hits.csv into global indices
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--keep-dir",
        type=Path,
        default=REPO_ROOT / "data" / "bridge_task_hits",
    )
    parser.add_argument(
        "--progress",
        type=Path,
        default=REPO_ROOT / "artifacts" / "openvla_bridge_split_v5" / "scan_progress.json",
    )
    parser.add_argument(
        "--hits-csv",
        type=Path,
        default=REPO_ROOT / "artifacts" / "openvla_bridge_split_v5" / "scan_shard_hits.csv",
    )
    parser.add_argument(
        "--remote-hits",
        type=Path,
        default=REPO_ROOT / "artifacts" / "openvla_bridge_split_v5" / "remote_hits.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.progress.exists():
        raise SystemExit(f"missing progress file: {args.progress}")

    progress = json.loads(args.progress.read_text(encoding="utf-8"))
    kept = progress.get("kept") or []
    if not kept:
        raise SystemExit("no kept shards in progress; run scan_remaining_bridge_shards.py first")

    version_dir = args.keep_dir / "bridge_dataset" / "1.0.0"
    version_dir.mkdir(parents=True, exist_ok=True)

    course_version = (
        REPO_ROOT / "data" / "bridge_course_subset" / "bridge_dataset" / "1.0.0"
    )
    shutil.copy(course_version / "features.json", version_dir / "features.json")
    original_info = json.loads((course_version / "dataset_info.original.json").read_text())
    train_tpl = next(item for item in original_info["splits"] if item["name"] == "train")

    local_total = len(kept)
    manifest_rows = []
    shard_lengths: list[int] = []
    for local_index, record in enumerate(kept):
        pending_name = record["local_name"]
        final_name = f"bridge_dataset-train.tfrecord-{local_index:05d}-of-{local_total:05d}"
        src = version_dir / pending_name
        dest = version_dir / final_name
        if not src.exists() and dest.exists():
            src = dest
        if not src.exists():
            raise FileNotFoundError(f"missing shard {src}")
        if src != dest:
            src.rename(dest)
        record = dict(record)
        record["local_name"] = final_name
        manifest_rows.append(record)
        shard_lengths.append(int(record["shard_length"]))

    offsets: dict[str, int] = {}
    running = 0
    for row in manifest_rows:
        offsets[row["remote_name"]] = running
        running += int(row["shard_length"])

    manifest = {
        "source": "scan_remaining_bridge_shards.py",
        "byte_budget": progress.get("kept_bytes"),
        "selected_bytes": progress.get("kept_bytes"),
        "splits": {"train": manifest_rows},
    }
    (version_dir / "subset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    train_split = dict(train_tpl)
    train_split["shardLengths"] = [str(length) for length in shard_lengths]
    train_split["numBytes"] = str(sum(int(row["bytes"]) for row in manifest_rows))
    patched = dict(original_info)
    patched["splits"] = [train_split]
    patched["description"] = (
        "Bridge train shards kept by remote scan for T1/T2 exact/near trajectories. "
        "See subset_manifest.json."
    )
    (version_dir / "dataset_info.json").write_text(
        json.dumps(patched, indent=2) + "\n", encoding="utf-8"
    )
    for statistics_path in version_dir.glob("dataset_statistics_*.json"):
        statistics_path.unlink()

    if not args.hits_csv.exists():
        raise SystemExit(f"missing hits csv: {args.hits_csv}")

    remote_rows: list[dict] = []
    with args.hits_csv.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            remote_name = row["remote_name"]
            global_index = offsets[remote_name] + int(row["episode_index"])
            remote_rows.append({
                "episode_index": global_index,
                "instruction": row["instruction"],
                "steps": int(row["steps"]),
                "remote_name": remote_name,
                "shard_episode_index": int(row["episode_index"]),
                "match_level": row["match_level"],
            })

    args.remote_hits.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "episode_index",
        "instruction",
        "steps",
        "remote_name",
        "shard_episode_index",
        "match_level",
    ]
    with args.remote_hits.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(remote_rows)

    from collections import Counter

    levels = Counter(row["match_level"] for row in remote_rows)
    summary = {
        "kept_shards": local_total,
        "remote_hit_trajectories": len(remote_rows),
        "match_level": dict(levels),
        "exact_t2": levels.get("exact_t2", 0),
        "manifest": str(version_dir / "subset_manifest.json"),
        "remote_hits": str(args.remote_hits),
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()