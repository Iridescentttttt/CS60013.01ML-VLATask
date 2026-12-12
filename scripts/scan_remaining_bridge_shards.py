"""Download leftover Bridge train shards one at a time and keep only task-like hits.

A shard is kept if any trajectory is exact/near T1 or T2. Generic plate/pot
placement is not enough, because those already exist in the local 460.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import shutil
import sys
import threading
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_bridge_subset import BASE_URL, download_bytes, remote_size

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.bridge_task_match import annotate, keep_from_remote_scan, normalize_instruction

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
    parser.add_argument("--max-shards", type=int, default=0, help="0 means scan all remaining train shards")
    parser.add_argument("--limit-bytes", type=int, default=40_000_000_000, help="stop after this much kept data")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel shard downloads (12-16 if bandwidth allows; network is the limit)",
    )
    parser.add_argument(
        "--no-byte-prefilter",
        action="store_true",
        help="always run TFDS even if shard bytes cannot contain T1/T2 hits",
    )
    return parser.parse_args()


def shard_bytes_might_have_hits(data: bytes) -> bool:
    """Shard-level check: skip TFDS when no trajectory could match exact/near T1/T2."""
    low = data.lower()
    t1 = b"spoon" in low and b"towel" in low
    has_in = (
        b" into " in low
        or b" in " in low
        or b"inside" in low
        or b" onto " in low
        or b" on " in low
    )
    t2 = (b"eggplant" in low and has_in) or (b"basket" in low and has_in)
    return t1 or t2


def remaining_train_shards(used: set[str]) -> list[tuple[str, int, int]]:
    remaining = []
    for index in range(1024):
        name = f"bridge_dataset-train.tfrecord-{index:05d}-of-01024"
        if name not in used:
            remaining.append((name, index, 1024))
    return remaining


def retry(fn, description: str, attempts: int = 5):
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as error:
            last_error = error
            wait = min(30, 4 * attempt)
            print(f"{description} failed ({attempt}/{attempts}): {error}; sleep {wait}s", flush=True)
            time.sleep(wait)
    raise last_error


def used_remote_names() -> set[str]:
    names = set()
    for relative in (
        "data/bridge_course_subset/bridge_dataset/1.0.0/subset_manifest.json",
        "data/bridge_keyword_extra/bridge_dataset/1.0.0/subset_manifest.json",
    ):
        payload = json.loads((REPO_ROOT / relative).read_text())
        for rows in payload["splits"].values():
            for row in rows:
                names.add(row["remote_name"])
    return names


def original_info() -> dict:
    path = REPO_ROOT / "data" / "bridge_course_subset" / "bridge_dataset" / "1.0.0" / "dataset_info.original.json"
    return json.loads(path.read_text())


def features_src() -> Path:
    return REPO_ROOT / "data" / "bridge_course_subset" / "bridge_dataset" / "1.0.0" / "features.json"


def train_split_info(info: dict) -> dict:
    return next(item for item in info["splits"] if item["name"] == "train")


def write_single_shard_metadata(version_dir: Path, shard_path: Path, shard_length: int, info: dict) -> None:
    shutil.copy(features_src(), version_dir / "features.json")
    split = dict(train_split_info(info))
    split["shardLengths"] = [str(shard_length)]
    split["numBytes"] = str(shard_path.stat().st_size)
    patched = dict(info)
    patched["splits"] = [split]
    patched["description"] = "Temporary single-shard Bridge scan."
    (version_dir / "dataset_info.json").write_text(json.dumps(patched, indent=2) + "\n")
    for statistics_path in version_dir.glob("dataset_statistics_*.json"):
        statistics_path.unlink()


def index_tmp_shard(data_dir: Path) -> list[dict]:
    import numpy as np
    import tensorflow as tf

    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass
    import tensorflow_datasets as tfds

    def to_text(value) -> str:
        item = np.asarray(value).reshape(-1)[0]
        return item.decode("utf-8") if isinstance(item, bytes) else str(item)

    builder = tfds.builder("bridge_dataset", data_dir=str(data_dir))
    dataset = builder.as_dataset(split="train", shuffle_files=False)
    rows = []
    for episode_index, episode in enumerate(tfds.as_numpy(dataset)):
        steps = list(episode["steps"])
        if not steps:
            continue
        instruction = to_text(steps[0]["language_instruction"])
        labels = annotate(instruction)
        rows.append({
            "episode_index": episode_index,
            "instruction": normalize_instruction(instruction),
            "steps": len(steps),
            **labels,
        })
    return rows


def load_progress(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"scanned": [], "kept": [], "kept_bytes": 0}


class ScanSharedState:
    """Thread-safe progress for parallel workers."""

    def __init__(self, progress: dict, progress_path: Path, limit_bytes: int) -> None:
        self.lock = threading.Lock()
        self.progress = progress
        self.progress_path = progress_path
        self.limit_bytes = limit_bytes
        self.stop = False

    def should_stop(self) -> bool:
        with self.lock:
            return self.stop or self.progress["kept_bytes"] >= self.limit_bytes

    def mark_stop(self) -> None:
        with self.lock:
            self.stop = True

    def record(self, remote_name: str, result: dict, writer: csv.DictWriter, hits_handle) -> None:
        with self.lock:
            if remote_name in self.progress["scanned"]:
                return
            self.progress["scanned"].append(remote_name)
            if result["hits"]:
                local_index = len(self.progress["kept"])
                local_name = f"bridge_dataset-train.tfrecord-{local_index:05d}-of-pending"
                tmp_shard = result["tmp_shard"]
                if tmp_shard is None:
                    raise RuntimeError(f"KEEP without tmp_shard: {remote_name}")
                shutil.copy2(tmp_shard, result["keep_version"] / local_name)
                size = int(result["size"])
                self.progress["kept"].append({
                    "remote_name": remote_name,
                    "remote_index": result["remote_index"],
                    "remote_total": result["remote_total"],
                    "local_name": local_name,
                    "bytes": size,
                    "shard_length": result["shard_length"],
                    "hits": len(result["hits"]),
                    "levels": sorted({row["match_level"] for row in result["hits"]}),
                })
                self.progress["kept_bytes"] += size
                for row in result["hits"]:
                    writer.writerow({
                        "remote_name": remote_name,
                        "remote_index": result["remote_index"],
                        "episode_index": row["episode_index"],
                        "match_level": row["match_level"],
                        "instruction": row["instruction"],
                        "steps": row["steps"],
                    })
                hits_handle.flush()
                print(
                    f"KEEP {remote_name} hits {len(result['hits'])} "
                    f"levels {sorted({row['match_level'] for row in result['hits']})}",
                    flush=True,
                )
            else:
                reason = result.get("drop_reason", "")
                suffix = f" ({reason})" if reason else ""
                print(
                    f"drop {remote_name} trajectories {result['trajectory_count']}{suffix}",
                    flush=True,
                )
            self.progress_path.write_text(json.dumps(self.progress, indent=2) + "\n")
            if self.progress["kept_bytes"] >= self.limit_bytes:
                self.stop = True
        tmp_root = result.get("tmp_root")
        if tmp_root:
            shutil.rmtree(tmp_root, ignore_errors=True)


def process_one_shard(
    remote_name: str,
    remote_index: int,
    remote_total: int,
    *,
    worker_id: int,
    keep_dir: Path,
    info: dict,
    lengths: list[str],
    byte_prefilter: bool,
    shared: ScanSharedState,
) -> dict:
    if shared.should_stop():
        return {"skipped": True}

    url = BASE_URL + remote_name
    size = retry(lambda: remote_size(url), f"HEAD {remote_name}")
    print(f"download {remote_name} {size / 1024**2:.1f} MiB [w{worker_id}]", flush=True)
    payload = retry(lambda: download_bytes(url, size), f"GET {remote_name}")

    shard_length = int(lengths[remote_index])
    drop_reason = ""
    rows: list[dict] = []
    tmp_root: Path | None = None
    tmp_shard: Path | None = None
    if byte_prefilter and not shard_bytes_might_have_hits(payload):
        drop_reason = "byte-prefilter"
    else:
        tmp_root = keep_dir / f"_scan_tmp_r{remote_index:05d}"
        tmp_version = tmp_root / "bridge_dataset" / "1.0.0"
        if tmp_root.exists():
            shutil.rmtree(tmp_root)
        tmp_version.mkdir(parents=True)
        tmp_shard = tmp_version / "bridge_dataset-train.tfrecord-00000-of-00001"
        tmp_shard.write_bytes(payload)
        write_single_shard_metadata(tmp_version, tmp_shard, shard_length, info)
        rows = index_tmp_shard(tmp_root)
    hits = [row for row in rows if keep_from_remote_scan(row["match_level"])]
    keep_version = keep_dir / "bridge_dataset" / "1.0.0"
    return {
        "skipped": False,
        "tmp_shard": tmp_shard,
        "tmp_root": tmp_root,
        "keep_version": keep_version,
        "size": size,
        "remote_index": remote_index,
        "remote_total": remote_total,
        "shard_length": shard_length,
        "hits": hits,
        "trajectory_count": len(rows),
        "drop_reason": drop_reason,
    }


def main() -> None:
    args = parse_args()
    args.progress.parent.mkdir(parents=True, exist_ok=True)
    args.hits_csv.parent.mkdir(parents=True, exist_ok=True)
    keep_version = args.keep_dir / "bridge_dataset" / "1.0.0"
    tmp_root = args.keep_dir / "_scan_tmp"
    tmp_version = tmp_root / "bridge_dataset" / "1.0.0"
    keep_version.mkdir(parents=True, exist_ok=True)

    info = original_info()
    lengths = train_split_info(info)["shardLengths"]
    used = used_remote_names()
    remaining = remaining_train_shards(used)
    progress = load_progress(args.progress)
    scanned = set(progress["scanned"])
    todo = [item for item in remaining if item[0] not in scanned]
    if args.max_shards:
        todo = todo[: args.max_shards]
    workers = max(1, args.workers)
    byte_prefilter = not args.no_byte_prefilter
    print(
        f"remaining unused train shards {len(remaining)} unscanned {len(todo)} "
        f"workers {workers} byte_prefilter {byte_prefilter}",
        flush=True,
    )

    write_header = not args.hits_csv.exists() or args.hits_csv.stat().st_size == 0
    hits_handle = args.hits_csv.open("a", encoding="utf-8", newline="")
    writer = csv.DictWriter(
        hits_handle,
        fieldnames=[
            "remote_name",
            "remote_index",
            "episode_index",
            "match_level",
            "instruction",
            "steps",
        ],
    )
    if write_header:
        writer.writeheader()

    shared = ScanSharedState(progress, args.progress, args.limit_bytes)

    def run_shard(item: tuple[str, int, int]) -> tuple[str, dict]:
        remote_name, remote_index, remote_total = item
        if shared.should_stop():
            return remote_name, {"skipped": True}
        result = process_one_shard(
            remote_name,
            remote_index,
            remote_total,
            worker_id=threading.get_ident() % 10000,
            keep_dir=args.keep_dir,
            info=info,
            lengths=lengths,
            byte_prefilter=byte_prefilter,
            shared=shared,
        )
        return remote_name, result

    try:
        if workers == 1:
            for shard_i, item in enumerate(todo, start=1):
                if shared.should_stop():
                    print("kept-byte limit reached", flush=True)
                    break
                remote_name, result = run_shard(item)
                if result.get("skipped"):
                    continue
                print(f"[{shard_i}/{len(todo)}] done {remote_name}", flush=True)
                shared.record(remote_name, result, writer, hits_handle)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(run_shard, item): item for item in todo}
                done_count = 0
                for future in as_completed(futures):
                    if shared.should_stop():
                        shared.mark_stop()
                    remote_name, result = future.result()
                    if result.get("skipped"):
                        continue
                    done_count += 1
                    print(f"[{done_count}/{len(todo)}] done {remote_name}", flush=True)
                    shared.record(remote_name, result, writer, hits_handle)
                    if shared.should_stop():
                        print("kept-byte limit reached", flush=True)
                        for pending in futures:
                            pending.cancel()
                        break
    finally:
        hits_handle.close()
        args.progress.write_text(json.dumps(shared.progress, indent=2) + "\n")
        progress = shared.progress

    print(
        json.dumps(
            {
                "scanned": len(progress["scanned"]),
                "kept_shards": len(progress["kept"]),
                "kept_gib": round(progress["kept_bytes"] / 1024**3, 3),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
