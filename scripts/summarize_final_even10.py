"""Write final_results/summary.json and summary.csv from per-model even10 evals."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "final_results"
LAYOUTS = [0, 6, 8, 10, 12, 14, 16, 18, 20, 22]
ORDER = ["base", "v1", "v3", "v4", "v5", "v6", "v15_acc", "v18_trainacc", "v20_trainacc", "ecot_base", "ecot_lora"]
TASKS = ("widowx_spoon_on_towel", "widowx_put_eggplant_in_basket")


def per_task(episodes: list[dict], task: str) -> dict:
    rows = [row for row in episodes if row.get("task") == task]
    ok = [int(row["layout_id"]) for row in rows if row.get("success") and row.get("layout_id") is not None]
    fail = [int(row["layout_id"]) for row in rows if not row.get("success") and row.get("layout_id") is not None]
    return {
        "successes": len(ok),
        "episodes": len(rows),
        "success_layouts": ok,
        "fail_layouts": fail,
    }


def load_model(label: str) -> dict | None:
    path = FINAL / label / "summary.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    episodes = payload.get("episodes") or []
    summary = payload.get("summary") or {}
    tasks = {task: per_task(episodes, task) for task in TASKS}
    return {
        "model": label,
        "checkpoint": summary.get("model", label),
        "episodes": len(episodes),
        "successes": sum(int(bool(row.get("success"))) for row in episodes),
        "per_task": tasks,
        "dir": str((FINAL / label).relative_to(ROOT)),
        "done": len(episodes) == 20,
    }


def main() -> None:
    FINAL.mkdir(parents=True, exist_ok=True)
    rows = []
    for label in ORDER:
        item = load_model(label)
        if item is None:
            rows.append({"model": label, "done": False, "episodes": 0, "successes": 0, "per_task": {}, "dir": str((FINAL / label).relative_to(ROOT))})
        else:
            rows.append(item)
    table = {
        "protocol": "config/eval_states_vm_layouts_even10.json",
        "layouts": LAYOUTS,
        "dropped": [2, 4],
        "image_size": 256,
        "control_freq": 5,
        "max_episode_steps": 60,
        "models": rows,
    }
    (FINAL / "summary.json").write_text(json.dumps(table, indent=2) + "\n")
    with (FINAL / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["model", "done", "spoon", "eggplant", "total", "spoon_ok_layouts", "eggplant_ok_layouts", "dir"],
        )
        writer.writeheader()
        for row in rows:
            spoon = row.get("per_task", {}).get("widowx_spoon_on_towel") or {}
            egg = row.get("per_task", {}).get("widowx_put_eggplant_in_basket") or {}
            writer.writerow(
                {
                    "model": row["model"],
                    "done": row.get("done"),
                    "spoon": f"{spoon.get('successes', 0)}/{spoon.get('episodes', 0)}",
                    "eggplant": f"{egg.get('successes', 0)}/{egg.get('episodes', 0)}",
                    "total": f"{row.get('successes', 0)}/{row.get('episodes', 0)}",
                    "spoon_ok_layouts": " ".join(str(x) for x in spoon.get("success_layouts") or []),
                    "eggplant_ok_layouts": " ".join(str(x) for x in egg.get("success_layouts") or []),
                    "dir": row.get("dir", ""),
                }
            )
    lines = [
        "# even10 短名单汇总",
        "",
        "评测协议：`config/eval_states_vm_layouts_even10.json`。官方 Visual Matching 偶数 layout 去掉 2、4，留下 **0 6 8 10 12 14 16 18 20 22**。每任务 10 次，共 20 次。5 Hz，最长 60 步，Lanczos 256。",
        "",
        "权重：v15 用 acc adapter，v18 / v20 用 train-acc adapter。v20 的视频从已有 even10 结果复制，未重跑。其余模型在 GPU 1 上新跑。",
        "",
        "| 模型 | 勺子 | 茄子 | 合计 | 勺子成功 layout | 茄子成功 layout |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        spoon = row.get("per_task", {}).get("widowx_spoon_on_towel") or {}
        egg = row.get("per_task", {}).get("widowx_put_eggplant_in_basket") or {}
        spoon_ok = " ".join(str(x) for x in spoon.get("success_layouts") or []) or "—"
        egg_ok = " ".join(str(x) for x in egg.get("success_layouts") or []) or "—"
        lines.append(
            f"| {row['model']} | {spoon.get('successes', 0)}/{spoon.get('episodes', 0)} | "
            f"{egg.get('successes', 0)}/{egg.get('episodes', 0)} | {row.get('successes', 0)}/{row.get('episodes', 0)} | "
            f"{spoon_ok} | {egg_ok} |"
        )
    lines.extend(
        [
            "",
            "OpenVLA 提交的 Final 仍是 v20 trainacc。`ecot_base` / `ecot_lora` 是另一条 Embodied-CoT 对照，共用 even10，不参与 OpenVLA 的 checkpoint 选择。",
            "",
            "`ecot_lora` 的 T1 layout 12、14、16、20 因推理服务 HTTP 500 中断（分别跑了 24、26、4、58 步）；其余 16 次跑满 60 步后失败。20 次均未成功。",
            "",
            "每个模型目录里有 `summary.json`、`episodes.csv` 和 20 段 mp4。总表：`summary.csv`。",
        ]
    )
    (FINAL / "README.md").write_text("\n".join(lines) + "\n")
    done = sum(1 for row in rows if row.get("done"))
    print(f"summarized {done}/{len(ORDER)} models -> {FINAL / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
