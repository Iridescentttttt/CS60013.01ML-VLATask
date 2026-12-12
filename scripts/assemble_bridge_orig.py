"""Build a full official Bridge RLDS folder named bridge_orig.

Hard-links shards already stored in the course / keyword / task-hit subsets,
then downloads the rest in parallel. This is the layout OpenVLA's
vla-scripts/finetune.py expects as --dataset_name bridge_orig.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_bridge_subset import BASE_URL, download, remote_size

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOTS = (
    REPO_ROOT / "data" / "bridge_course_subset" / "bridge_dataset" / "1.0.0",
    REPO_ROOT / "data" / "bridge_keyword_extra" / "bridge_dataset" / "1.0.0",
    REPO_ROOT / "data" / "bridge_task_hits" / "bridge_dataset" / "1.0.0",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "bridge_orig" / "1.0.0",
    )
    parser.add_argument("--workers", type=int, default=40)
    return parser.parse_args()


def local_copies() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for version_dir in SOURCE_ROOTS:
        manifest_path = version_dir / "subset_manifest.json"
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rows in manifest["splits"].values():
            for row in rows:
                path = version_dir / row["local_name"]
                if path.exists():
                    found[row["remote_name"]] = path
    return found


def link_or_skip(src: Path, dest: Path) -> str:
    if dest.exists() and dest.stat().st_size == src.stat().st_size:
        return "exists"
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    dest.hardlink_to(src)
    return "linked"


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    info_src = SOURCE_ROOTS[0] / "dataset_info.original.json"
    features_src = SOURCE_ROOTS[0] / "features.json"
    shutil.copy(features_src, args.output_dir / "features.json")
    shutil.copy(info_src, args.output_dir / "dataset_info.json")

    owned = local_copies()
    info = json.loads(info_src.read_text(encoding="utf-8"))
    jobs: list[tuple[str, int]] = []
    linked = 0
    for split in info["splits"]:
        name = split["name"]
        total = len(split["shardLengths"])
        width = 5
        for index in range(total):
            remote_name = f"bridge_dataset-{name}.tfrecord-{index:0{width}d}-of-{total:0{width}d}"
            dest = args.output_dir / remote_name
            src = owned.get(remote_name)
            if src is not None:
                link_or_skip(src, dest)
                linked += 1
            elif dest.exists() and dest.stat().st_size > 0:
                continue
            else:
                jobs.append((remote_name, 0))

    print(f"linked existing shards {linked}; need download {len(jobs)}", flush=True)

    def fetch(remote_name: str) -> str:
        dest = args.output_dir / remote_name
        url = BASE_URL + remote_name
        last_error = None
        for attempt in range(1, 5):
            try:
                size = remote_size(url)
                download(url, dest, size)
                return remote_name
            except Exception as error:
                last_error = error
                wait = min(20, 3 * attempt)
                print(f"retry {remote_name} {attempt}/4: {error}", flush=True)
                time.sleep(wait)
        raise last_error

    done = 0
    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(fetch, name): name for name, _ in jobs}
        for future in as_completed(futures):
            name = futures[future]
            try:
                future.result()
                done += 1
                if done % 10 == 0 or done == len(jobs):
                    print(f"downloaded {done}/{len(jobs)} latest {name}", flush=True)
            except Exception as error:
                failed.append(name)
                print(f"FAIL {name}: {error}", flush=True)

    present = list(args.output_dir.glob("bridge_dataset-*.tfrecord-*"))
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "linked": linked,
                "downloaded": done,
                "failed": failed,
                "shard_files": len(present),
            },
            indent=2,
        ),
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
