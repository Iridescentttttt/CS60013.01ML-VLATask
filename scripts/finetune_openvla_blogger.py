"""Blogger-style OpenVLA LoRA, without wandb.

Matches the public OpenVLA LoRA recipe that fits a 24 GB GPU:
discrete action tokens, LoRA rank 32 on all linear layers, lr 5e-4,
random 90% image crop. Logs loss and action-token accuracy to a jsonl file.

Stage v11 streams whatever Bridge shards are already in the snapshot.
Stage v12 continues that adapter on the task-related v5 trajectories.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import tensorflow as tf

try:
    tf.config.set_visible_devices([], "GPU")
except RuntimeError:
    pass

import tensorflow_datasets as tfds
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from torch.optim import AdamW
from transformers import AutoModelForVision2Seq, AutoProcessor

from finetune_openvla_bridge import (
    IGNORE_INDEX,
    V5_SOURCE_DIRS,
    ActionTokenizer,
    bridge_stats,
    augment_image,
    build_example,
    count_parameters,
    normalize_action,
    evaluate_loss,
    keep_step_mask,
    merge_adapter,
    to_text,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v23"), required=True)
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "models" / "openvla-7b")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "bridge_blogger",
    )
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--val-interval", type=int, default=10)
    parser.add_argument("--val-samples", type=int, default=32)
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--init-adapter", type=Path, default=None)
    parser.add_argument("--val-start", type=int, default=1, help="Skip validation until this step.")
    parser.add_argument("--extra-demos", type=Path, action="append", default=None)
    parser.add_argument("--demo-mix", type=float, default=0.5)
    parser.add_argument("--shuffle-buffer", type=int, default=4096)
    return parser.parse_args()


def stage_paths(stage: str) -> dict[str, Path]:
    parent = {"v12": "v11", "v14": "v13", "v16": "v15"}.get(stage, stage)
    return {
        "output": REPO_ROOT / "checkpoints" / f"openvla_bridge_lora_{stage}",
        "merged": REPO_ROOT / "models" / f"openvla-7b-bridge-lora-{stage}",
        "log": REPO_ROOT / "logs" / f"openvla_bridge_lora_{stage}.jsonl",
        "init_adapter": REPO_ROOT / "checkpoints" / f"openvla_bridge_lora_{parent}" / "final_adapter",
    }


def sample_from_step(step, instruction: str) -> dict:
    image = np.asarray(step["observation"]["image_0"])
    return {
        "image": Image.fromarray(image).convert("RGB"),
        "action": np.asarray(step["action"], dtype=np.float32),
        "instruction": instruction,
    }


def iter_split_steps(
    data_dir: Path,
    split: str,
    episode_ids: set[int] | None,
    *,
    drop_still: bool = False,
    min_xyz: float = 0.005,
    min_rotation: float = 0.02,
    gripper_pad: int = 2,
):
    builder = tfds.builder("bridge_dataset", data_dir=str(data_dir))
    if split not in builder.info.splits:
        return
    dataset = builder.as_dataset(split=split, shuffle_files=True)
    for episode_index, episode in enumerate(tfds.as_numpy(dataset)):
        if episode_ids is not None and episode_index not in episode_ids:
            continue
        steps = list(episode["steps"])
        if not steps:
            continue
        instruction = to_text(steps[0]["language_instruction"]).lower()
        actions = [np.asarray(step["action"], dtype=np.float32) for step in steps]
        if drop_still:
            mask = keep_step_mask(actions, min_xyz, min_rotation, gripper_pad, False)
        else:
            mask = np.ones(len(steps), dtype=bool)
        for step, keep in zip(steps, mask):
            if not keep:
                continue
            yield sample_from_step(step, instruction)


def cache_some(
    data_dir: Path,
    split: str,
    limit: int,
    rng: random.Random,
    *,
    drop_still: bool = False,
) -> list[dict]:
    cached = []
    for sample in iter_split_steps(data_dir, split, None, drop_still=drop_still):
        cached.append(sample)
        if len(cached) >= limit * 4:
            break
    if len(cached) > limit:
        cached = rng.sample(cached, limit)
    return cached


def task_episode_ids(object_or_task_only: bool = False) -> dict[str, set[int]]:
    grouped: dict[str, set[int]] = {}
    csv_path = REPO_ROOT / "artifacts" / "openvla_bridge_split_v5" / "train.csv"
    objects = ("spoon", "towel", "eggplant", "basket")
    task_levels = {"exact_t1", "near_t1", "exact_t2", "near_t2"}
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            instruction = (row.get("instruction") or "").lower()
            level = row.get("match_level") or ""
            if object_or_task_only and level not in task_levels and not any(word in instruction for word in objects):
                continue
            grouped.setdefault(row["source"], set()).add(int(row["episode_index"]))
    return grouped


def load_extra_demos(path: Path) -> list[dict]:
    payload = np.load(path, allow_pickle=True)
    images = payload["images"]
    actions = payload["actions"]
    instructions = payload["instructions"]
    samples = []
    for image, action, instruction in zip(images, actions, instructions):
        samples.append({
            "image": Image.fromarray(np.asarray(image)).convert("RGB"),
            "action": np.asarray(action, dtype=np.float32),
            "instruction": str(instruction),
        })
    return samples


def make_stream(
    stage: str,
    shuffle_buffer: int,
    rng: random.Random,
    *,
    drop_still: bool = False,
    extra_demos: list[dict] | None = None,
    demo_mix: float = 0.0,
):
    buffer: list[dict] = []

    def push_and_draw(sample: dict):
        buffer.append(sample)
        if len(buffer) < shuffle_buffer:
            if len(buffer) % 500 == 0:
                print(f"shuffle buffer {len(buffer)}/{shuffle_buffer}", flush=True)
            return None
        index = rng.randrange(len(buffer))
        drawn = buffer.pop(index)
        return drawn

    if stage in {"v12", "v14", "v16", "v17", "v19", "v20", "v21", "v23"}:
        cached = []
        episodes = task_episode_ids(object_or_task_only=(stage in {"v17", "v19", "v20", "v21", "v23"}))
        for source, episode_ids in episodes.items():
            data_dir = V5_SOURCE_DIRS[source]
            print(f"caching task trajectories from {source}", flush=True)
            cached.extend(iter_split_steps(data_dir, "train", episode_ids, drop_still=drop_still))
        if not cached:
            raise RuntimeError(f"{stage}: no task-related steps")
        # v20 and v21 add success frames into the same pool, sampled in proportion to length.
        bridge_steps = len(cached)
        if stage in {"v20", "v21", "v23"} and extra_demos:
            cached.extend(extra_demos)
        print(
            f"cached task steps {bridge_steps} extra demos {len(extra_demos or [])} pool {len(cached)}",
            flush=True,
        )
        while True:
            if extra_demos and stage not in {"v20", "v21", "v23"} and rng.random() < demo_mix:
                yield extra_demos[rng.randrange(len(extra_demos))]
            else:
                yield cached[rng.randrange(len(cached))]

    if stage in {"v13", "v15", "v18"}:
        sources = [(REPO_ROOT / "data" / "bridge_full", "train", None)]
    else:
        sources = [(REPO_ROOT / "data" / "bridge_blogger", "train", None)]

    while True:
        progressed = False
        for data_dir, split, episode_ids in sources:
            for sample in iter_split_steps(data_dir, split, episode_ids, drop_still=drop_still):
                progressed = True
                drawn = push_and_draw(sample)
                if drawn is not None:
                    yield drawn
        if not progressed:
            raise RuntimeError(f"{stage}: dataset produced no steps")
        if len(buffer) < shuffle_buffer:
            rng.shuffle(buffer)
            while buffer:
                yield buffer.pop()


def build_batch(samples, processor, action_tokenizer, stats, device, *, image_aug, aug_rng):
    """Right-pad several examples into one forward. Action labels stay on the real tokens."""
    images = []
    input_rows = []
    label_rows = []
    for sample in samples:
        image = sample["image"].convert("RGB")
        if image_aug:
            image = augment_image(image, aug_rng)
        images.append(image)
        normalized = normalize_action(sample["action"], stats)
        action_text = action_tokenizer.encode_action(normalized)
        prompt = f"In: What action should the robot take to {sample['instruction']}?\nOut: {action_text}</s>"
        token_ids = processor.tokenizer(prompt, add_special_tokens=True, return_tensors="pt")["input_ids"][0]
        example_labels = token_ids.clone()
        example_labels[: -(int(normalized.shape[0]) + 1)] = IGNORE_INDEX
        input_rows.append(token_ids)
        label_rows.append(example_labels)
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = 0
    width = max(int(row.shape[0]) for row in input_rows)
    input_ids = torch.full((len(input_rows), width), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((len(input_rows), width), dtype=torch.long)
    labels = torch.full((len(input_rows), width), IGNORE_INDEX, dtype=torch.long)
    for index, (token_ids, example_labels) in enumerate(zip(input_rows, label_rows)):
        length = int(token_ids.shape[0])
        input_ids[index, :length] = token_ids
        attention_mask[index, :length] = 1
        labels[index, :length] = example_labels
    pixel_values = processor.image_processor(images, return_tensors="pt")["pixel_values"]
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "pixel_values": pixel_values.to(device=device, dtype=torch.bfloat16),
        "labels": labels.to(device),
    }


def action_token_metrics(logits, labels, action_tokenizer: ActionTokenizer) -> tuple[float, float]:
    """Blogger / OpenVLA metrics: action-token accuracy and continuous L1.

    Image patches make logits longer than the text labels, so the text tokens
    are the suffix. Only tokens above the action-token threshold count.
    """
    gold = labels[:, 1:]
    num_patches = int(logits.shape[1] - labels.shape[1])
    if num_patches < 0 or logits.shape[1] <= num_patches + 1:
        return 0.0, 0.0
    predicted = logits[:, num_patches:-1, :].argmax(dim=-1)
    if predicted.shape[1] != gold.shape[1]:
        return 0.0, 0.0
    mask = gold.gt(action_tokenizer.action_token_begin_idx)
    count = int(mask.sum())
    if count == 0:
        return 0.0, 0.0
    accuracy = float((predicted.eq(gold) & mask).sum().item()) / float(count)
    pred_ids = predicted[mask].detach().to(dtype=torch.long).cpu().numpy()
    gold_ids = gold[mask].detach().to(dtype=torch.long).cpu().numpy()
    vocab = int(action_tokenizer.tokenizer.vocab_size)
    centers = action_tokenizer.bin_centers

    def decode(token_ids: np.ndarray) -> np.ndarray:
        bins = np.clip(vocab - token_ids - 1, 0, centers.shape[0] - 1)
        return centers[bins]

    l1 = float(np.mean(np.abs(decode(pred_ids) - decode(gold_ids))))
    return accuracy, l1


def probe_metrics(model, samples, processor, action_tokenizer, stats, device) -> dict[str, float]:
    losses = []
    accuracies = []
    l1s = []
    model.eval()
    with torch.inference_mode():
        for sample in samples:
            batch = build_example(
                sample,
                processor,
                action_tokenizer,
                stats,
                device,
                image_aug=False,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    pixel_values=batch["pixel_values"],
                    labels=batch["labels"],
                )
            losses.append(float(output.loss.item()))
            accuracy, l1 = action_token_metrics(output.logits, batch["labels"], action_tokenizer)
            accuracies.append(accuracy)
            l1s.append(l1)
    model.train()
    return {
        "val_loss": float(np.mean(losses)) if losses else 0.0,
        "val_action_accuracy": float(np.mean(accuracies)) if accuracies else 0.0,
        "val_l1_loss": float(np.mean(l1s)) if l1s else 0.0,
    }


def load_model(args, paths: dict[str, Path]):
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    base = AutoModelForVision2Seq.from_pretrained(
        args.model,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(args.device)
    base.language_model.config.use_cache = False
    base.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()
    for module_name in ("vision_backbone", "projector"):
        for parameter in getattr(base, module_name).parameters():
            parameter.requires_grad = False
    if args.init_adapter is not None or args.stage in {"v12", "v14", "v16", "v17", "v19", "v20", "v21", "v23"}:
        adapter_dir = args.init_adapter or paths["init_adapter"]
        print(f"resume adapter {adapter_dir}", flush=True)
        model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=True)
    else:
        model = get_peft_model(
            base,
            LoraConfig(
                r=args.lora_rank,
                lora_alpha=min(16, args.lora_rank),
                lora_dropout=0.0,
                target_modules="all-linear",
                bias="none",
                task_type="CAUSAL_LM",
                init_lora_weights="gaussian",
            ),
        )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    for _name, parameter in model.named_parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    return processor, model


def main() -> None:
    args = parse_args()
    if args.max_steps <= 0:
        args.max_steps = 3000 if args.stage in {"v20", "v23"} else (2000 if args.stage in {"v15", "v16", "v17", "v18", "v19", "v21"} else (1200 if args.stage in {"v11", "v13"} else 800))
    drop_still = args.stage in {"v13", "v14", "v16", "v17", "v18", "v19", "v20", "v21", "v23"}
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    paths = stage_paths(args.stage)
    paths["output"].mkdir(parents=True, exist_ok=True)
    paths["log"].parent.mkdir(parents=True, exist_ok=True)

    print(f"stage {args.stage} max_steps {args.max_steps}", flush=True)
    processor, model = load_model(args, paths)
    stats = bridge_stats(args.model)
    action_tokenizer = ActionTokenizer(processor.tokenizer)
    parameter_count = count_parameters(model)
    print(
        f"trainable {parameter_count['trainable']} / {parameter_count['total']} "
        f"({parameter_count['trainable_ratio']:.4%})",
        flush=True,
    )
    val_samples = []
    if args.val_samples <= 0:
        print("val probe disabled", flush=True)
    elif args.stage in {"v11", "v13", "v15", "v18"}:
        if args.stage == "v11":
            val_dir = REPO_ROOT / "data" / "bridge_blogger"
        else:
            val_dir = REPO_ROOT / "data" / "bridge_full"
        val_samples = cache_some(val_dir, "val", args.val_samples, rng, drop_still=drop_still)
    else:
        val_csv = REPO_ROOT / "artifacts" / "openvla_bridge_split_v5" / "val.csv"
        ids = set()
        objects = ("spoon", "towel", "eggplant", "basket")
        task_levels = {"exact_t1", "near_t1", "exact_t2", "near_t2"}
        for row in csv.DictReader(val_csv.open(encoding="utf-8-sig")):
            instruction = (row.get("instruction") or "").lower()
            level = row.get("match_level") or ""
            if args.stage in {"v17", "v19", "v20", "v21", "v23"} and level not in task_levels and not any(word in instruction for word in objects):
                continue
            ids.add(int(row["episode_index"]))
        val_dir = V5_SOURCE_DIRS["course_subset"]
        for sample in iter_split_steps(val_dir, "val", ids, drop_still=drop_still):
            val_samples.append(sample)
            if len(val_samples) >= args.val_samples:
                break
    print(f"val probe {len(val_samples)}", flush=True)

    config = {
        "stage": args.stage,
        "method": "blogger_lora_discrete",
        "base_model": str(args.model),
        "init_adapter": str(args.init_adapter or paths["init_adapter"]) if args.stage in {"v12", "v14", "v16", "v17", "v19", "v20", "v21", "v23"} else "",
        "drop_still": drop_still,
        "min_xyz": 0.005,
        "min_rotation": 0.02,
        "gripper_pad": 2,
        "lora_rank": args.lora_rank,
        "lora_alpha": min(16, args.lora_rank),
        "lora_targets": "all-linear",
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "grad_accumulation_steps": args.grad_accumulation_steps,
        "max_steps": args.max_steps,
        "image_aug": True,
        "wandb": False,
        "normalization": "base checkpoint bridge_orig q01/q99",
        "parameters": parameter_count,
    }
    (paths["output"] / "train_config.json").write_text(json.dumps(config, indent=2) + "\n")

    optimizer = AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
    )
    extra_demos = []
    for demo_path in args.extra_demos or []:
        loaded = load_extra_demos(demo_path)
        print(f"extra demos {demo_path.name} frames {len(loaded)}", flush=True)
        extra_demos.extend(loaded)
    config["extra_demo_frames"] = len(extra_demos)
    (paths["output"] / "train_config.json").write_text(json.dumps(config, indent=2) + "\n")
    stream = make_stream(
        args.stage,
        args.shuffle_buffer,
        rng,
        drop_still=drop_still,
        extra_demos=extra_demos,
        demo_mix=args.demo_mix,
    )
    model.train()
    log_mode = "a" if args.start_step > 0 and paths["log"].exists() else "w"
    log_file = paths["log"].open(log_mode, encoding="utf-8")
    started = time.time()
    best_loss = float("inf")
    best_accuracy = -1.0
    best_train_accuracy = -1.0
    best_loss_step = 0
    best_accuracy_step = 0
    best_train_accuracy_step = 0
    selection_path = paths["output"] / "selection.json"
    if args.start_step > 0 and selection_path.exists():
        previous = json.loads(selection_path.read_text())
        if previous.get("best_val_loss") is not None:
            best_loss = float(previous["best_val_loss"])
            best_loss_step = int(previous.get("best_val_loss_step") or 0)
        if previous.get("best_val_action_accuracy") is not None:
            best_accuracy = float(previous["best_val_action_accuracy"])
            best_accuracy_step = int(previous.get("best_val_action_accuracy_step") or 0)
        if previous.get("best_train_action_accuracy") is not None:
            best_train_accuracy = float(previous["best_train_action_accuracy"])
            best_train_accuracy_step = int(previous.get("best_train_action_accuracy_step") or 0)
    if val_samples:
        schedule = f"val every {args.val_interval}, log every {args.log_every}, no early stop"
    else:
        schedule = f"no val, log every {args.log_every}, save best train acc and the last step"
    print(
        f"steps {args.start_step + 1}-{args.max_steps}, batch {args.batch_size} x accum {args.grad_accumulation_steps}, "
        f"{schedule}",
        flush=True,
    )

    for step in range(args.start_step + 1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        accumulated = 0.0
        accuracies = []
        l1_losses = []
        for _micro in range(args.grad_accumulation_steps):
            samples = [next(stream) for _ in range(args.batch_size)]
            batch = build_batch(
                samples,
                processor,
                action_tokenizer,
                stats,
                args.device,
                image_aug=True,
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
            accuracy, l1 = action_token_metrics(output.logits, batch["labels"], action_tokenizer)
            accuracies.append(accuracy)
            l1_losses.append(l1)
        torch.nn.utils.clip_grad_norm_(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            1.0,
        )
        optimizer.step()
        record = {
            "step": step,
            "train_loss": accumulated / args.grad_accumulation_steps,
            "action_accuracy": float(np.mean(accuracies)),
            "l1_loss": float(np.mean(l1_losses)),
            "elapsed_seconds": round(time.time() - started, 1),
        }
        do_val = bool(val_samples) and step >= args.val_start and (
            step % args.val_interval == 0 or step == args.max_steps
        )
        if do_val:
            record.update(probe_metrics(
                model, val_samples, processor, action_tokenizer, stats, args.device
            ))
            if record["val_loss"] < best_loss:
                best_loss = record["val_loss"]
                best_loss_step = step
                loss_dir = paths["output"] / "best_loss_adapter"
                model.save_pretrained(loss_dir)
                processor.save_pretrained(loss_dir)
                record["saved_best_loss"] = True
            if record["val_action_accuracy"] > best_accuracy:
                best_accuracy = record["val_action_accuracy"]
                best_accuracy_step = step
                acc_dir = paths["output"] / "best_acc_adapter"
                model.save_pretrained(acc_dir)
                processor.save_pretrained(acc_dir)
                record["saved_best_val_acc"] = True
        if (do_val or not val_samples) and record["action_accuracy"] > best_train_accuracy:
            best_train_accuracy = record["action_accuracy"]
            best_train_accuracy_step = step
            train_acc_dir = paths["output"] / "best_train_acc_adapter"
            model.save_pretrained(train_acc_dir)
            processor.save_pretrained(train_acc_dir)
            record["saved_best_train_acc"] = True
        if do_val:
            print(
                f"step {step} train {record['train_loss']:.4f} "
                f"acc {record['action_accuracy']:.3f} l1 {record['l1_loss']:.4f} "
                f"val {record['val_loss']:.4f} val_acc {record['val_action_accuracy']:.3f}",
                flush=True,
            )
        elif step % args.log_every == 0:
            print(
                f"step {step} train {record['train_loss']:.4f} "
                f"acc {record['action_accuracy']:.3f} l1 {record['l1_loss']:.4f}",
                flush=True,
            )
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

    log_file.close()
    final_dir = paths["output"] / "final_adapter"
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    selection = {
        "max_steps": args.max_steps,
        "early_stop": False,
        "best_val_loss": None if best_loss == float("inf") else best_loss,
        "best_val_loss_step": best_loss_step,
        "best_val_action_accuracy": None if best_accuracy < 0 else best_accuracy,
        "best_val_action_accuracy_step": best_accuracy_step,
        "best_train_action_accuracy": None if best_train_accuracy < 0 else best_train_accuracy,
        "best_train_action_accuracy_step": best_train_accuracy_step,
        "metrics": ["train_loss", "action_accuracy", "l1_loss", "val_loss", "val_action_accuracy", "val_l1_loss"],
    }
    (paths["output"] / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(f"trained all {args.max_steps} steps; selection {selection}", flush=True)
    del model
    torch.cuda.empty_cache()
    if val_samples:
        merge_plan = (
            ("loss", "best_loss_adapter"),
            ("acc", "best_acc_adapter"),
            ("trainacc", "best_train_acc_adapter"),
        )
    else:
        merge_plan = (
            ("final", "final_adapter"),
            ("trainacc", "best_train_acc_adapter"),
        )
    for tag, folder in merge_plan:
        adapter = paths["output"] / folder
        if not adapter.exists():
            adapter = final_dir
        merged = Path(str(paths["merged"]) + f"-{tag}")
        merge_adapter(args.model, adapter, merged, args.device)
        print(f"merged {tag} model to {merged}", flush=True)


if __name__ == "__main__":
    main()
