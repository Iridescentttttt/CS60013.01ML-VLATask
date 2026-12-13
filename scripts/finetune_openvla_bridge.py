"""LoRA-finetune OpenVLA-7B. The default settings are the submitted v3 run.

v3 keeps keyword trajectories from the course subset and the extra Bridge
shards, then drops still timesteps. The Final adapter is chosen by validation
action-token loss. SimplerEnv success is not used for that choice.

Actions are normalized with the base checkpoint's bridge_orig q01/q99
statistics, so inference keeps unnorm_key=bridge_orig. The gripper dimension
is left in its recorded 0/1 range, matching the base model's mask.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import tensorflow as tf

try:
    tf.config.set_visible_devices([], "GPU")
except RuntimeError:
    pass

import numpy as np
import tensorflow_datasets as tfds
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from torch.optim import AdamW
from transformers import AutoModelForVision2Seq, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
IGNORE_INDEX = -100
DEFAULT_LORA_TARGETS = ["q_proj", "v_proj"]
TASK_KEYWORDS = ("spoon", "towel", "eggplant", "basket")
V5_SOURCE_DIRS = {
    "course_subset": REPO_ROOT / "data" / "bridge_course_subset",
    "keyword_extra": REPO_ROOT / "data" / "bridge_keyword_extra",
    "task_hits": REPO_ROOT / "data" / "bridge_task_hits",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "models" / "openvla-7b")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "bridge_course_subset")
    parser.add_argument("--train-csv", type=Path, default=REPO_ROOT / "artifacts" / "openvla_bridge_split" / "train.csv")
    parser.add_argument("--val-csv", type=Path, default=REPO_ROOT / "artifacts" / "openvla_bridge_split" / "test.csv")
    parser.add_argument("--extra-data-dir", type=Path, default=REPO_ROOT / "data" / "bridge_keyword_extra")
    parser.add_argument(
        "--extra-train-csv",
        type=Path,
        default=REPO_ROOT / "artifacts" / "openvla_bridge_split" / "train_extra_keywords.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "checkpoints" / "openvla_bridge_lora_v3")
    parser.add_argument("--merged-dir", type=Path, default=REPO_ROOT / "models" / "openvla-7b-bridge-lora-v3")
    parser.add_argument("--log-path", type=Path, default=REPO_ROOT / "logs" / "openvla_bridge_lora_v3.jsonl")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--grad-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--val-interval", type=int, default=50)
    parser.add_argument("--val-samples", type=int, default=64)
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=4,
        help="Stop after this many non-improving val checks. Set 0 to disable early stop.",
    )
    parser.add_argument("--early-stop-delta", type=float, default=0.02)
    parser.add_argument(
        "--save-train-acc",
        action="store_true",
        help="Also keep the adapter with the highest train action-token accuracy.",
    )
    parser.add_argument(
        "--save-final",
        action="store_true",
        help="Always write final_adapter at the last completed step.",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Skip merging adapters into full models (adapters only).",
    )
    parser.add_argument("--min-xyz", type=float, default=0.005)
    parser.add_argument("--min-rotation", type=float, default=0.02)
    parser.add_argument(
        "--keep-all-steps",
        action="store_true",
        help="全量数据探究：保留关键词轨迹的全部时间步，不作为 Final。",
    )
    parser.add_argument("--recipe", choices=("v3", "v5", "official"), default="v3")
    parser.add_argument(
        "--lora-targets",
        default="q_proj,v_proj",
        help="comma-separated module names, or all-linear for OpenVLA README style",
    )
    parser.add_argument(
        "--image-aug",
        action="store_true",
        help="random 90%% area crop resize (OpenVLA LoRA finetune default)",
    )
    parser.add_argument("--gripper-pad", type=int, default=0, help="Keep this many still frames around gripper open/close.")
    parser.add_argument("--instruction-mix", type=float, default=0.0, help="Probability of replacing exact-task text with the eval instruction.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_episode_ids(path: Path) -> set[int]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {int(row["episode_index"]) for row in csv.DictReader(handle)}


def to_text(value) -> str:
    item = np.asarray(value).reshape(-1)[0]
    return item.decode("utf-8") if isinstance(item, bytes) else str(item)


def keeps_motion(action: np.ndarray, previous: np.ndarray | None, min_xyz: float, min_rotation: float) -> bool:
    moving = np.linalg.norm(action[:3]) >= min_xyz or np.linalg.norm(action[3:6]) >= min_rotation
    gripper_change = previous is not None and abs(float(action[6]) - float(previous[6])) >= 0.5
    return bool(moving or gripper_change)


def keep_step_mask(
    actions: list[np.ndarray],
    min_xyz: float,
    min_rotation: float,
    gripper_pad: int,
    keep_all_steps: bool,
) -> np.ndarray:
    count = len(actions)
    if keep_all_steps:
        return np.ones(count, dtype=bool)
    keep = np.zeros(count, dtype=bool)
    gripper_events = []
    previous = None
    for index, action in enumerate(actions):
        gripper_change = previous is not None and abs(float(action[6]) - float(previous[6])) >= 0.5
        if keeps_motion(action, previous, min_xyz, min_rotation):
            keep[index] = True
        if gripper_change:
            gripper_events.append(index)
        previous = action
    pad = max(int(gripper_pad), 0)
    for index in gripper_events:
        keep[max(0, index - pad) : min(count, index + pad + 1)] = True
    return keep


def choose_instruction(row: dict, mix: float, rng: random.Random) -> str:
    original = row.get("instruction") or ""
    canonical = row.get("canonical_instruction") or original
    level = row.get("match_level") or ""
    if mix > 0 and level in {"exact_t1", "exact_t2"} and rng.random() < mix:
        return canonical
    return original


def load_split(
    data_dir: Path,
    split: str,
    episode_ids: set[int],
    min_xyz: float,
    min_rotation: float,
    keep_all_steps: bool = False,
    require_keywords: bool = True,
    gripper_pad: int = 0,
    episode_meta: dict[int, dict] | None = None,
    instruction_mix: float = 0.0,
    rng: random.Random | None = None,
    as_episodes: bool = False,
) -> tuple[list[dict], dict[str, int]]:
    builder = tfds.builder("bridge_dataset", data_dir=str(data_dir))
    dataset = builder.as_dataset(split=split, shuffle_files=False)
    samples = []
    seen = 0
    kept_episodes = 0
    skipped_keyword = 0
    skipped_still = 0
    mixer = rng or random.Random(0)
    for episode_index, episode in enumerate(tfds.as_numpy(dataset)):
        if episode_index not in episode_ids:
            continue
        steps = list(episode["steps"])
        if not steps:
            continue
        seen += 1
        instruction = to_text(steps[0]["language_instruction"]).lower()
        meta = (episode_meta or {}).get(episode_index, {})
        if require_keywords and not any(keyword in instruction for keyword in TASK_KEYWORDS):
            skipped_keyword += 1
            if seen == len(episode_ids):
                break
            continue
        kept_episodes += 1
        actions = [np.asarray(step["action"], dtype=np.float32) for step in steps]
        mask = keep_step_mask(actions, min_xyz, min_rotation, gripper_pad, keep_all_steps)
        chosen = choose_instruction(
            {
                "instruction": meta.get("instruction") or instruction,
                "canonical_instruction": meta.get("canonical_instruction") or instruction,
                "match_level": meta.get("match_level") or "",
            },
            instruction_mix,
            mixer,
        )
        weight = float(meta.get("weight") or 1.0)
        episode_jpegs: list[bytes] = []
        episode_actions: list[np.ndarray] = []
        for step, action, keep in zip(steps, actions, mask):
            if not keep:
                skipped_still += 1
                continue
            image = Image.fromarray(np.asarray(step["observation"]["image_0"])).convert("RGB")
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=95)
            jpeg = buffer.getvalue()
            if as_episodes:
                episode_jpegs.append(jpeg)
                episode_actions.append(action)
            else:
                samples.append({
                    "jpeg": jpeg,
                    "instruction": chosen,
                    "action": action,
                    "weight": weight,
                })
        if as_episodes and episode_actions:
            samples.append({
                "instruction": chosen,
                "weight": weight,
                "jpegs": episode_jpegs,
                "actions": episode_actions,
            })
        if seen == len(episode_ids):
            break
        if kept_episodes % 20 == 0:
            print(f"cached {kept_episodes} {split} trajectories from {data_dir.name}", flush=True)
    if not samples:
        raise RuntimeError(f"{split}: no training samples left after filters in {data_dir}")
    return samples, {
        "episodes_in_split_list": seen,
        "kept_episodes": kept_episodes,
        "skipped_other_instructions": skipped_keyword,
        "skipped_still_steps": skipped_still,
        "kept_steps": sum(len(sample["actions"]) for sample in samples) if as_episodes else len(samples),
        "kept_episodes_with_steps": len(samples) if as_episodes else kept_episodes,
        "keep_all_steps": keep_all_steps,
        "gripper_pad": gripper_pad,
    }


def parse_lora_targets(spec: str):
    spec = spec.strip()
    if spec == "all-linear":
        return "all-linear"
    return [item.strip() for item in spec.split(",") if item.strip()]


def augment_image(image: Image.Image, rng: random.Random) -> Image.Image:
    """OpenVLA image_aug: fixed-scale 0.9 crop plus brightness jitter."""
    from PIL import ImageEnhance

    width, height = image.size
    crop_w = max(1, int(round(width * 0.9)))
    crop_h = max(1, int(round(height * 0.9)))
    left = rng.randint(0, max(0, width - crop_w))
    top = rng.randint(0, max(0, height - crop_h))
    cropped = image.crop((left, top, left + crop_w, top + crop_h)).resize((width, height), Image.BILINEAR)
    return ImageEnhance.Brightness(cropped).enhance(1.0 + rng.uniform(-0.2, 0.2))


def load_recipe_csv(
    csv_path: Path,
    split: str,
    min_xyz: float,
    min_rotation: float,
    keep_all_steps: bool,
    gripper_pad: int,
    instruction_mix: float,
    rng: random.Random,
    as_episodes: bool = False,
    require_keywords: bool = True,
    task_only: bool = False,
) -> tuple[list[dict], dict]:
    grouped: dict[str, dict[int, dict]] = {}
    objects = ("spoon", "towel", "eggplant", "basket")
    task_levels = {"exact_t1", "near_t1", "exact_t2", "near_t2"}
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if task_only:
                instruction = (row.get("instruction") or "").lower()
                level = row.get("match_level") or ""
                if level not in task_levels and not any(word in instruction for word in objects):
                    continue
            grouped.setdefault(row["source"], {})[int(row["episode_index"])] = row
    samples: list[dict] = []
    filters: dict[str, dict] = {}
    for source, meta in grouped.items():
        data_dir = V5_SOURCE_DIRS.get(source)
        if data_dir is None or not data_dir.exists():
            print(f"skip source {source}: data dir missing", flush=True)
            continue
        part_samples, part_filter = load_split(
            data_dir,
            split,
            set(meta),
            min_xyz,
            min_rotation,
            keep_all_steps,
            require_keywords,
            gripper_pad,
            meta,
            instruction_mix,
            rng,
            as_episodes,
        )
        samples.extend(part_samples)
        filters[source] = part_filter
        print(f"loaded {len(part_samples)} items from {source}", flush=True)
    if not samples:
        raise RuntimeError(f"{csv_path}: no samples after v5 recipe filters")
    return samples, filters


def bridge_stats(model_dir: Path) -> dict:
    config = json.loads((model_dir / "config.json").read_text())
    return config["norm_stats"]["bridge_orig"]["action"]


def normalize_action(action: np.ndarray, stats: dict) -> np.ndarray:
    mask = np.asarray(stats["mask"], dtype=bool)
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    scale = np.maximum(high - low, 1e-8)
    normalized = np.clip(2.0 * (action - low) / scale - 1.0, -1.0, 1.0)
    raw = np.clip(action, -1.0, 1.0)
    return np.where(mask, normalized, raw).astype(np.float64)


class ActionTokenizer:
    def __init__(self, tokenizer, bins: int = 256):
        self.tokenizer = tokenizer
        self.n_bins = bins
        self.bins = np.linspace(-1, 1, bins)
        self.bin_centers = (self.bins[:-1] + self.bins[1:]) / 2.0
        self.action_token_begin_idx = int(tokenizer.vocab_size - (bins + 1))

    def encode_action(self, action: np.ndarray) -> str:
        discretized = np.digitize(np.clip(action, -1, 1), self.bins)
        token_ids = list(self.tokenizer.vocab_size - discretized)
        return self.tokenizer.decode(token_ids)


def build_example(
    sample: dict,
    processor,
    action_tokenizer: ActionTokenizer,
    stats: dict,
    device: str,
    *,
    image_aug: bool = False,
    aug_rng: random.Random | None = None,
):
    image = sample.get("image")
    if image is None:
        image = Image.open(io.BytesIO(sample["jpeg"])).convert("RGB")
    else:
        image = image.convert("RGB")
    if image_aug:
        image = augment_image(image, aug_rng or random.Random(0))
    normalized = normalize_action(sample["action"], stats)
    action_text = action_tokenizer.encode_action(normalized)
    prompt = f"In: What action should the robot take to {sample['instruction']}?\nOut: {action_text}</s>"
    encoded = processor.tokenizer(prompt, add_special_tokens=True, return_tensors="pt")
    image_inputs = processor.image_processor(image, return_tensors="pt")
    input_ids = encoded["input_ids"]
    labels = input_ids.clone()
    labels[:, : -(normalized.shape[0] + 1)] = IGNORE_INDEX
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": encoded["attention_mask"].to(device),
        "pixel_values": image_inputs["pixel_values"].to(device=device, dtype=torch.bfloat16),
        "labels": labels.to(device),
    }


def action_token_metrics(logits, labels, action_tokenizer: ActionTokenizer) -> float:
    gold = labels[:, 1:]
    num_patches = int(logits.shape[1] - labels.shape[1])
    if num_patches < 0 or logits.shape[1] <= num_patches + 1:
        return 0.0
    predicted = logits[:, num_patches:-1, :].argmax(dim=-1)
    if predicted.shape[1] != gold.shape[1]:
        return 0.0
    mask = gold.gt(action_tokenizer.action_token_begin_idx)
    count = int(mask.sum())
    if count == 0:
        return 0.0
    return float((predicted.eq(gold) & mask).sum().item()) / float(count)


def evaluate_loss(
    model,
    samples: list[dict],
    processor,
    action_tokenizer,
    stats: dict,
    device: str,
    *,
    image_aug: bool = False,
    aug_rng: random.Random | None = None,
) -> float:
    metrics = evaluate_metrics(
        model,
        samples,
        processor,
        action_tokenizer,
        stats,
        device,
        image_aug=image_aug,
        aug_rng=aug_rng,
    )
    return metrics["val_loss"]


def evaluate_metrics(
    model,
    samples: list[dict],
    processor,
    action_tokenizer,
    stats: dict,
    device: str,
    *,
    image_aug: bool = False,
    aug_rng: random.Random | None = None,
) -> dict[str, float]:
    model.eval()
    losses = []
    accuracies = []
    with torch.inference_mode():
        for sample in samples:
            batch = build_example(
                sample,
                processor,
                action_tokenizer,
                stats,
                device,
                image_aug=image_aug,
                aug_rng=aug_rng,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    pixel_values=batch["pixel_values"],
                    labels=batch["labels"],
                )
            losses.append(float(output.loss.item()))
            accuracies.append(action_token_metrics(output.logits, batch["labels"], action_tokenizer))
    model.train()
    return {
        "val_loss": float(np.mean(losses)) if losses else 0.0,
        "val_action_accuracy": float(np.mean(accuracies)) if accuracies else 0.0,
    }


def count_parameters(model) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": total, "trainable": trainable, "trainable_ratio": trainable / total}


def merge_adapter(base_dir: Path, adapter_dir: Path, output_dir: Path, device: str) -> None:
    processor = AutoProcessor.from_pretrained(base_dir, trust_remote_code=True)
    base = AutoModelForVision2Seq.from_pretrained(
        base_dir,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output_dir, safe_serialization=True)
    processor.save_pretrained(output_dir)
    for name in ("configuration_prismatic.py", "modeling_prismatic.py", "processing_prismatic.py"):
        source = base_dir / name
        target = output_dir / name
        if source.exists() and not target.exists():
            target.write_bytes(source.read_bytes())
    del merged, base
    torch.cuda.empty_cache()
    print(f"merged model saved to {output_dir}", flush=True)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.recipe in {"v5", "official"}:
        args.train_csv = REPO_ROOT / "artifacts" / "openvla_bridge_split_v5" / "train.csv"
        args.val_csv = REPO_ROOT / "artifacts" / "openvla_bridge_split_v5" / "val.csv"
    if args.recipe == "v5":
        if args.gripper_pad == 0:
            args.gripper_pad = 2
        if args.instruction_mix == 0.0:
            args.instruction_mix = 0.5
        args.output_dir = args.output_dir if args.output_dir != REPO_ROOT / "checkpoints" / "openvla_bridge_lora_v3" else REPO_ROOT / "checkpoints" / "openvla_bridge_lora_v5"
        args.merged_dir = args.merged_dir if args.merged_dir != REPO_ROOT / "models" / "openvla-7b-bridge-lora-v3" else REPO_ROOT / "models" / "openvla-7b-bridge-lora-v5"
        args.log_path = args.log_path if args.log_path != REPO_ROOT / "logs" / "openvla_bridge_lora_v3.jsonl" else REPO_ROOT / "logs" / "openvla_bridge_lora_v5.jsonl"
    if args.recipe == "official":
        args.instruction_mix = 0.0
        args.gripper_pad = 0
        if args.lora_rank == 8:
            args.lora_rank = 32
        if args.learning_rate == 1e-4:
            args.learning_rate = 5e-4
        if args.lora_alpha == 16 and args.lora_rank == 32:
            pass
        if args.lora_targets == "q_proj,v_proj":
            args.lora_targets = "all-linear"
        if not args.image_aug:
            args.image_aug = True
        if args.max_steps == 1200:
            args.max_steps = 1200
        args.output_dir = REPO_ROOT / "checkpoints" / "openvla_bridge_lora_v10_official"
        args.merged_dir = REPO_ROOT / "models" / "openvla-7b-bridge-lora-v10"
        args.log_path = REPO_ROOT / "logs" / "openvla_bridge_lora_v10_official.jsonl"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.log_path.parent.mkdir(parents=True, exist_ok=True)

    print("loading Bridge trajectories", flush=True)
    rng = random.Random(args.seed)
    if args.recipe in {"v5", "official"}:
        require_keywords = args.recipe != "official"
        train_samples, train_filter = load_recipe_csv(
            args.train_csv,
            "train",
            args.min_xyz,
            args.min_rotation,
            args.keep_all_steps,
            args.gripper_pad,
            args.instruction_mix,
            rng,
            require_keywords=require_keywords,
        )
        val_samples, val_filter = load_recipe_csv(
            args.val_csv,
            "val",
            args.min_xyz,
            args.min_rotation,
            args.keep_all_steps,
            args.gripper_pad,
            0.0,
            rng,
            require_keywords=require_keywords,
        )
    else:
        train_samples, train_filter = load_split(
            args.data_dir,
            "train",
            read_episode_ids(args.train_csv),
            args.min_xyz,
            args.min_rotation,
            args.keep_all_steps,
            True,
            args.gripper_pad,
        )
        if args.extra_train_csv.exists() and args.extra_data_dir.exists():
            extra_samples, extra_filter = load_split(
                args.extra_data_dir,
                "train",
                read_episode_ids(args.extra_train_csv),
                args.min_xyz,
                args.min_rotation,
                args.keep_all_steps,
                True,
                args.gripper_pad,
            )
            train_samples.extend(extra_samples)
            train_filter["extra"] = extra_filter
            print(f"added extra keyword samples {len(extra_samples)}", flush=True)
        val_samples, val_filter = load_split(
            args.data_dir,
            "val",
            read_episode_ids(args.val_csv),
            args.min_xyz,
            args.min_rotation,
            args.keep_all_steps,
            True,
            args.gripper_pad,
        )
    print(f"train samples {len(train_samples)} val samples {len(val_samples)}", flush=True)
    print(f"train filter {train_filter}", flush=True)
    print(f"val filter {val_filter}", flush=True)
    val_probe = rng.sample(val_samples, min(args.val_samples, len(val_samples)))

    stats = bridge_stats(args.model)
    print(f"loading {args.model}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        args.model,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(args.device)
    model.language_model.config.use_cache = False
    model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    for module_name in ("vision_backbone", "projector"):
        for parameter in getattr(model, module_name).parameters():
            parameter.requires_grad = False
    lora_targets = parse_lora_targets(args.lora_targets)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=min(args.lora_alpha, args.lora_rank),
            lora_dropout=0.0,
            target_modules=lora_targets,
            bias="none",
            task_type="CAUSAL_LM",
            init_lora_weights="gaussian",
        ),
    )
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    parameter_count = count_parameters(model)
    print(
        f"trainable {parameter_count['trainable']} / {parameter_count['total']} "
        f"({parameter_count['trainable_ratio']:.4%})",
        flush=True,
    )
    action_tokenizer = ActionTokenizer(processor.tokenizer)
    optimizer = AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=args.learning_rate)
    config = {
        "base_model": str(args.model),
        "train_trajectories": len(read_episode_ids(args.train_csv)),
        "train_samples": len(train_samples),
        "val_trajectories": len(read_episode_ids(args.val_csv)),
        "val_samples": len(val_samples),
        "max_steps": args.max_steps,
        "grad_accumulation_steps": args.grad_accumulation_steps,
        "effective_batch_size": args.grad_accumulation_steps,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_targets": lora_targets if isinstance(lora_targets, list) else str(lora_targets),
        "image_aug": args.image_aug,
        "precision": "base weights and forward bfloat16; trainable LoRA weights float32",
        "task_keywords": list(TASK_KEYWORDS),
        "min_xyz": args.min_xyz,
        "min_rotation": args.min_rotation,
        "keep_all_steps": args.keep_all_steps,
        "recipe": args.recipe,
        "gripper_pad": args.gripper_pad,
        "instruction_mix": args.instruction_mix,
        "motion_filter": "disabled; every timestep in a keyword trajectory is kept" if args.keep_all_steps else "translation/rotation/gripper change, plus still frames within gripper-pad of a gripper event",
        "train_filter": train_filter,
        "val_filter": val_filter,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_delta": args.early_stop_delta,
        "save_train_acc": args.save_train_acc,
        "save_final": args.save_final,
        "normalization": "base checkpoint bridge_orig q01/q99, gripper unmasked",
        "final_rule": (
            "lowest validation action-token loss"
            + ("; highest train action-token accuracy" if args.save_train_acc else "")
            + ("; final step adapter" if args.save_final else "")
            + ("; early stop disabled" if args.early_stop_patience <= 0 else "; early stop when val loss stops improving")
            + "; SimplerEnv is not used"
        ),
        "parameters": parameter_count,
        "seed": args.seed,
    }
    (args.output_dir / "train_config.json").write_text(json.dumps(config, indent=2) + "\n")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    best_val = float("inf")
    best_dir = args.output_dir / "best_adapter"
    best_train_acc = -1.0
    best_train_acc_step = 0
    train_acc_dir = args.output_dir / "best_train_acc_adapter"
    final_dir = args.output_dir / "final_adapter"
    stall = 0
    log_file = args.log_path.open("w", encoding="utf-8")
    order = list(range(len(train_samples)))
    rng.shuffle(order)
    cursor = 0
    running_loss = 0.0
    started = time.time()

    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        accumulated = 0.0
        accuracies = []
        for _ in range(args.grad_accumulation_steps):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            if args.recipe == "v5":
                weights = [max(float(sample.get("weight") or 1.0), 1e-6) for sample in train_samples]
                sample = train_samples[rng.choices(range(len(train_samples)), weights=weights, k=1)[0]]
            else:
                sample = train_samples[order[cursor]]
                cursor += 1
            batch = build_example(
                sample,
                processor,
                action_tokenizer,
                stats,
                args.device,
                image_aug=args.image_aug,
                aug_rng=rng,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    pixel_values=batch["pixel_values"],
                    labels=batch["labels"],
                )
                loss = output.loss / args.grad_accumulation_steps
            loss.backward()
            accumulated += float(output.loss.item())
            accuracies.append(action_token_metrics(output.logits.detach(), batch["labels"], action_tokenizer))
        torch.nn.utils.clip_grad_norm_((parameter for parameter in model.parameters() if parameter.requires_grad), 1.0)
        warmup_scale = min(1.0, step / max(args.warmup_steps, 1))
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate * warmup_scale
        optimizer.step()
        train_acc = float(np.mean(accuracies)) if accuracies else 0.0
        running_loss += accumulated / args.grad_accumulation_steps
        record = {
            "step": step,
            "train_loss": accumulated / args.grad_accumulation_steps,
            "action_accuracy": train_acc,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": round(time.time() - started, 1),
        }
        if args.save_train_acc and train_acc > best_train_acc:
            best_train_acc = train_acc
            best_train_acc_step = step
            model.save_pretrained(train_acc_dir)
            processor.save_pretrained(train_acc_dir)
            record["saved_best_train_acc"] = True
        if step % args.val_interval == 0 or step == args.max_steps:
            val_metrics = evaluate_metrics(
                model,
                val_probe,
                processor,
                action_tokenizer,
                stats,
                args.device,
                image_aug=False,
            )
            val_loss = val_metrics["val_loss"]
            record["val_loss"] = val_loss
            record["val_action_accuracy"] = val_metrics["val_action_accuracy"]
            record["mean_train_loss"] = running_loss / max(1, args.val_interval if step % args.val_interval == 0 else (step % args.val_interval or args.val_interval))
            running_loss = 0.0
            if val_loss < best_val - args.early_stop_delta:
                best_val = val_loss
                stall = 0
                model.save_pretrained(best_dir)
                processor.save_pretrained(best_dir)
                record["saved_best"] = True
            else:
                stall += 1
                record["stall"] = stall
            print(
                f"step {step} train {record['train_loss']:.4f} acc {train_acc:.3f} "
                f"val {val_loss:.4f} val_acc {val_metrics['val_action_accuracy']:.3f} "
                f"best {best_val:.4f} stall {stall}",
                flush=True,
            )
            if args.early_stop_patience > 0 and stall >= args.early_stop_patience:
                print(f"early stop at step {step}", flush=True)
                if args.save_final:
                    model.save_pretrained(final_dir)
                    processor.save_pretrained(final_dir)
                    record["saved_final"] = True
                log_file.write(json.dumps(record) + "\n")
                log_file.flush()
                log_file.close()
                _finish_run(
                    args,
                    model,
                    best_dir,
                    best_val,
                    train_acc_dir,
                    best_train_acc,
                    best_train_acc_step,
                    final_dir,
                )
                return
        elif step % 10 == 0:
            print(f"step {step} train {record['train_loss']:.4f} acc {train_acc:.3f}", flush=True)
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

    if args.save_final:
        model.save_pretrained(final_dir)
        processor.save_pretrained(final_dir)
        print(f"final adapter saved at step {args.max_steps}: {final_dir}", flush=True)
    log_file.close()
    _finish_run(
        args,
        model,
        best_dir,
        best_val,
        train_acc_dir,
        best_train_acc,
        best_train_acc_step,
        final_dir,
    )


def _finish_run(
    args,
    model,
    best_dir: Path,
    best_val: float,
    train_acc_dir: Path,
    best_train_acc: float,
    best_train_acc_step: int,
    final_dir: Path,
) -> None:
    selection = {
        "best_val_loss": None if best_val == float("inf") else best_val,
        "best_train_action_accuracy": None if best_train_acc < 0 else best_train_acc,
        "best_train_action_accuracy_step": best_train_acc_step,
        "final_adapter": str(final_dir) if args.save_final and final_dir.exists() else None,
        "best_train_acc_adapter": str(train_acc_dir) if args.save_train_acc and train_acc_dir.exists() else None,
        "best_adapter": str(best_dir) if best_dir.exists() else None,
    }
    (args.output_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(f"best validation loss {best_val:.4f} at {best_dir}", flush=True)
    if args.save_train_acc:
        print(f"best train acc {best_train_acc:.3f} at step {best_train_acc_step}: {train_acc_dir}", flush=True)
    del model
    torch.cuda.empty_cache()
    if args.no_merge:
        print("skip merge (--no-merge)", flush=True)
        return
    if best_dir.exists():
        merge_adapter(args.model, best_dir, args.merged_dir, args.device)
    if args.save_train_acc and train_acc_dir.exists():
        merge_adapter(args.model, train_acc_dir, Path(str(args.merged_dir) + "-trainacc"), args.device)
    if args.save_final and final_dir.exists():
        merge_adapter(args.model, final_dir, Path(str(args.merged_dir) + "-final"), args.device)


if __name__ == "__main__":
    main()
