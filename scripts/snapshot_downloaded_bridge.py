"""Freeze complete Bridge shards into a TFDS folder the trainer can read.

The parallel downloader keeps writing into data/bridge_orig. This snapshot
hard-links only finished files and rewrites dataset_info.json so shard names
are contiguous.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "data" / "bridge_orig" / "1.0.0"
DST = REPO_ROOT / "data" / "bridge_blogger" / "bridge_dataset" / "1.0.0"
NAME_RE = re.compile(r"bridge_dataset-(train|val)\.tfrecord-(\d+)-of-(\d+)$")


def main() -> None:
    info = json.loads((SRC / "dataset_info.json").read_text(encoding="utf-8"))
    lengths = {split["name"]: [int(x) for x in split["shardLengths"]] for split in info["splits"]}
    grouped: dict[str, list[tuple[int, Path]]] = {"train": [], "val": []}
    for path in sorted(SRC.iterdir()):
        if path.suffix == ".partial" or path.name.endswith(".partial"):
            continue
        match = NAME_RE.search(path.name)
        if not match or path.stat().st_size < 1_000_000:
            continue
        split, index, _total = match.group(1), int(match.group(2)), int(match.group(3))
        if index >= len(lengths[split]):
            continue
        grouped[split].append((index, path))

    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    shutil.copy(SRC / "features.json", DST / "features.json")

    patched_splits = []
    manifest = {"splits": {}}
    for split_info in info["splits"]:
        split = split_info["name"]
        chosen = sorted(grouped.get(split) or [])
        if not chosen:
            continue
        total = len(chosen)
        shard_lengths = []
        records = []
        for local_index, (remote_index, src) in enumerate(chosen):
            local_name = f"bridge_dataset-{split}.tfrecord-{local_index:05d}-of-{total:05d}"
            dest = DST / local_name
            dest.hardlink_to(src)
            shard_lengths.append(str(lengths[split][remote_index]))
            records.append({
                "remote_index": remote_index,
                "local_name": local_name,
                "bytes": src.stat().st_size,
            })
        updated = dict(split_info)
        updated["shardLengths"] = shard_lengths
        updated["numBytes"] = str(sum(row["bytes"] for row in records))
        patched_splits.append(updated)
        manifest["splits"][split] = records
        print(f"{split} shards {total}", flush=True)

    patched = dict(info)
    patched["splits"] = patched_splits
    patched["description"] = "Snapshot of Bridge shards finished before the full download completed."
    (DST / "dataset_info.json").write_text(json.dumps(patched, indent=2) + "\n", encoding="utf-8")
    (DST / "snapshot_manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(DST.parent.parent)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
