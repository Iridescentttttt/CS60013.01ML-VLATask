"""v6 OpenVLA-OFT-lite: same v5 data, continuous L1 action chunks.

The backbone is still OpenVLA-7B + LoRA on q_proj/v_proj. Discrete 256-bin
action tokens are replaced by an MLP that reads the last prompt hidden state
and predicts `chunk_size` continuous 7-DoF actions. Validation is L1 on the
normalized chunk. Inference uses receding horizon (first action only), so
evaluate_openvla_widowx.py does not change.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from torch.optim import AdamW
from transformers import AutoModelForVision2Seq, AutoProcessor

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from finetune_openvla_bridge import (  # noqa: E402
    DEFAULT_LORA_TARGETS,
    REPO_ROOT,
    bridge_stats,
    count_parameters,
    load_recipe_csv,
    normalize_action,
    read_episode_ids,
)
from oft_action_head import ActionChunkHead  # noqa: E402
from oft_forward import encode_image, encode_prompt, last_hidden  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "models" / "openvla-7b")
    parser.add_argument("--train-csv", type=Path, default=REPO_ROOT / "artifacts" / "openvla_bridge_split_v5" / "train.csv")
    parser.add_argument("--val-csv", type=Path, default=REPO_ROOT / "artifacts" / "openvla_bridge_split_v5" / "val.csv")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "checkpoints" / "openvla_bridge_oft_v6")
    parser.add_argument("--merged-dir", type=Path, default=REPO_ROOT / "models" / "openvla-7b-bridge-oft-v6")
    parser.add_argument("--log-path", type=Path, default=REPO_ROOT / "logs" / "openvla_bridge_oft_v6.jsonl")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--grad-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--val-interval", type=int, default=50)
    parser.add_argument("--val-samples", type=int, default=64)
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=4,
        help="Stop after this many non-improving val checks. Set 0 to disable.",
    )
    parser.add_argument("--early-stop-delta", type=float, default=0.005)
    parser.add_argument(
        "--task-only",
        action="store_true",
        help="Keep exact/near or spoon/towel/eggplant/basket trajectories (v17/v20 pool).",
    )
    parser.add_argument("--save-train-acc", action="store_true")
    parser.add_argument("--save-final", action="store_true")
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--min-xyz", type=float, default=0.005)
    parser.add_argument("--min-rotation", type=float, default=0.02)
    parser.add_argument("--gripper-pad", type=int, default=2)
    parser.add_argument("--instruction-mix", type=float, default=0.5)
    parser.add_argument("--history-frames", type=int, default=0, help="0 = current frame only; 1 = also feed the previous frame.")
    parser.add_argument("--use-gripper-state", action="store_true", help="Concatenate previous gripper command onto the action head.")
    parser.add_argument("--require-keywords", action="store_true", help="Keep only instructions that mention spoon, towel, eggplant, or basket.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def expand_chunks(episodes: list[dict], chunk_size: int, stats: dict) -> list[dict]:
    windows = []
    for episode in episodes:
        normalized = [normalize_action(action, stats) for action in episode["actions"]]
        for index, jpeg in enumerate(episode["jpegs"]):
            chunk = normalized[index : index + chunk_size]
            if not chunk:
                continue
            while len(chunk) < chunk_size:
                chunk.append(chunk[-1])
            prev_jpeg = episode["jpegs"][index - 1] if index else jpeg
            prev_gripper = float(episode["actions"][index - 1][6]) if index else 1.0
            windows.append({
                "jpeg": jpeg,
                "jpeg_prev": prev_jpeg,
                "gripper": np.float32(prev_gripper),
                "instruction": episode["instruction"],
                "weight": episode["weight"],
                "action_chunk": np.stack(chunk, axis=0).astype(np.float32),
            })
    if not windows:
        raise RuntimeError("no action-chunk windows after expanding v5 episodes")
    return windows


def build_prompt_inputs(sample: dict, processor, device: str, history_frames: int) -> dict:
    image = Image.open(io.BytesIO(sample["jpeg"])).convert("RGB")
    input_ids, attention_mask = encode_prompt(processor, sample["instruction"], device)
    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pixel_values": encode_image(processor, image, device),
        "gripper": torch.tensor([[float(sample.get("gripper", 1.0))]], device=device, dtype=torch.float32),
    }
    if history_frames > 0:
        prev = Image.open(io.BytesIO(sample.get("jpeg_prev") or sample["jpeg"])).convert("RGB")
        batch["pixel_prev"] = encode_image(processor, prev, device)
    return batch


def predict_chunk(model, action_head, batch: dict) -> torch.Tensor:
    hidden = last_hidden(
        model,
        batch["input_ids"],
        batch["attention_mask"],
        batch["pixel_values"],
        batch.get("pixel_prev"),
    ).float()
    extra = batch.get("gripper") if action_head.extra_dim else None
    with torch.autocast("cuda", enabled=False):
        return action_head(hidden.float(), extra)


def bin_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    """Exact 256-bin match, the same accuracy the discrete runs log."""
    edges = np.linspace(-1.0, 1.0, 256)
    pred_bins = np.digitize(np.clip(pred, -1.0, 1.0), edges)
    gold_bins = np.digitize(np.clip(target, -1.0, 1.0), edges)
    return float(np.mean(pred_bins == gold_bins))


def evaluate_l1(model, action_head, samples: list[dict], processor, device: str, history_frames: int) -> tuple[float, float]:
    model.eval()
    action_head.eval()
    losses = []
    accuracies = []
    with torch.inference_mode():
        for sample in samples:
            batch = build_prompt_inputs(sample, processor, device, history_frames)
            target = torch.as_tensor(sample["action_chunk"], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = predict_chunk(model, action_head, batch)
            losses.append(float(F.l1_loss(pred[0], target).item()))
            accuracies.append(bin_accuracy(
                pred[0].float().cpu().numpy(),
                target.float().cpu().numpy(),
            ))
    model.train()
    action_head.train()
    return float(np.mean(losses)), float(np.mean(accuracies))


def hidden_size_of(model) -> int:
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", None) if config is not None else None
    if text_config is not None and hasattr(text_config, "hidden_size"):
        return int(text_config.hidden_size)
    language_model = getattr(model, "language_model", None)
    if language_model is not None:
        return int(language_model.config.hidden_size)
    raise RuntimeError("could not read LLM hidden size from OpenVLA config")


def save_oft(model, action_head, processor, output_dir: Path, extra: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    torch.save(action_head.state_dict(), output_dir / "action_head.pt")
    (output_dir / "oft_config.json").write_text(json.dumps(extra, indent=2) + "\n")


def merge_oft(base_dir: Path, adapter_dir: Path, output_dir: Path) -> None:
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
    for name in ("action_head.pt", "oft_config.json"):
        shutil.copy2(adapter_dir / name, output_dir / name)
    for name in ("configuration_prismatic.py", "modeling_prismatic.py", "processing_prismatic.py"):
        source = base_dir / name
        if source.exists():
            shutil.copy2(source, output_dir / name)
    del merged, base
    torch.cuda.empty_cache()
    print(f"merged OFT model saved to {output_dir}", flush=True)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.log_path.parent.mkdir(parents=True, exist_ok=True)

    print("loading Bridge episodes for OFT chunks", flush=True)
    rng = random.Random(args.seed)
    require_keywords = False if args.task_only else args.require_keywords
    train_episodes, train_filter = load_recipe_csv(
        args.train_csv,
        "train",
        args.min_xyz,
        args.min_rotation,
        False,
        args.gripper_pad,
        args.instruction_mix,
        rng,
        True,
        require_keywords,
        args.task_only,
    )
    val_episodes, val_filter = load_recipe_csv(
        args.val_csv,
        "val",
        args.min_xyz,
        args.min_rotation,
        False,
        args.gripper_pad,
        0.0,
        rng,
        True,
        require_keywords,
        args.task_only,
    )
    stats = bridge_stats(args.model)
    train_samples = expand_chunks(train_episodes, args.chunk_size, stats)
    val_samples = expand_chunks(val_episodes, args.chunk_size, stats)
    print(f"train windows {len(train_samples)} val windows {len(val_samples)}", flush=True)
    print(f"train filter {train_filter}", flush=True)
    print(f"val filter {val_filter}", flush=True)
    val_probe = rng.sample(val_samples, min(args.val_samples, len(val_samples)))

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
    hidden_size = hidden_size_of(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            target_modules=DEFAULT_LORA_TARGETS,
            bias="none",
            task_type="CAUSAL_LM",
            init_lora_weights="gaussian",
        ),
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    extra_dim = 1 if args.use_gripper_state else 0
    action_head = ActionChunkHead(hidden_size, args.chunk_size, 7, extra_dim=extra_dim).to(args.device)
    action_head.train()
    parameter_count = count_parameters(model)
    head_params = sum(parameter.numel() for parameter in action_head.parameters())
    print(
        f"trainable LoRA {parameter_count['trainable']} / {parameter_count['total']} "
        f"({parameter_count['trainable_ratio']:.4%}); action head {head_params}",
        flush=True,
    )
    lora_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(
        [
            {"params": lora_params, "lr": args.learning_rate},
            {"params": list(action_head.parameters()), "lr": args.head_lr},
        ]
    )
    oft_meta = {
        "hidden_size": hidden_size,
        "chunk_size": args.chunk_size,
        "action_dim": 7,
        "extra_dim": extra_dim,
        "history_frames": int(args.history_frames),
        "use_gripper_state": bool(args.use_gripper_state),
        "unnorm_key": "bridge_orig",
        "inference": "receding_horizon_first_action",
    }
    config = {
        "base_model": str(args.model),
        "recipe": "task_only" if args.task_only else "v5",
        "task_only": bool(args.task_only),
        "method": "oft_lite_l1_chunk_history_gripper" if args.history_frames or args.use_gripper_state else "oft_lite_l1_chunk",
        "history_frames": int(args.history_frames),
        "use_gripper_state": bool(args.use_gripper_state),
        "train_trajectories": len(read_episode_ids(args.train_csv)),
        "train_episodes_loaded": len(train_episodes),
        "train_windows": len(train_samples),
        "val_trajectories": len(read_episode_ids(args.val_csv)),
        "val_episodes_loaded": len(val_episodes),
        "val_windows": len(val_samples),
        "max_steps": args.max_steps,
        "grad_accumulation_steps": args.grad_accumulation_steps,
        "effective_batch_size": args.grad_accumulation_steps,
        "learning_rate": args.learning_rate,
        "head_lr": args.head_lr,
        "warmup_steps": args.warmup_steps,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_targets": DEFAULT_LORA_TARGETS,
        "chunk_size": args.chunk_size,
        "precision": "base weights and forward bfloat16; trainable LoRA and action head float32",
        "gripper_pad": args.gripper_pad,
        "instruction_mix": args.instruction_mix,
        "train_filter": train_filter,
        "val_filter": val_filter,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_delta": args.early_stop_delta,
        "save_train_acc": args.save_train_acc,
        "save_final": args.save_final,
        "normalization": "base checkpoint bridge_orig q01/q99, gripper unmasked",
        "final_rule": (
            "lowest validation L1"
            + ("; highest train 256-bin accuracy" if args.save_train_acc else "")
            + ("; final step adapter" if args.save_final else "")
            + ("; early stop disabled" if args.early_stop_patience <= 0 else "; early stop when val L1 stalls")
            + "; SimplerEnv is not used"
        ),
        "parameters": parameter_count,
        "action_head_parameters": head_params,
        "oft": oft_meta,
        "seed": args.seed,
    }
    (args.output_dir / "train_config.json").write_text(json.dumps(config, indent=2) + "\n")

    model.train()
    best_val = float("inf")
    best_val_step = 0
    best_dir = args.output_dir / "best_adapter"
    best_train_acc = -1.0
    best_train_acc_step = 0
    train_acc_dir = args.output_dir / "best_train_acc_adapter"
    final_dir = args.output_dir / "final_adapter"
    stall = 0
    log_file = args.log_path.open("w", encoding="utf-8")
    running_loss = 0.0
    started = time.time()
    weights = [max(float(sample.get("weight") or 1.0), 1e-6) for sample in train_samples]

    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        accumulated = 0.0
        accuracies = []
        for _ in range(args.grad_accumulation_steps):
            sample = train_samples[rng.choices(range(len(train_samples)), weights=weights, k=1)[0]]
            batch = build_prompt_inputs(sample, processor, args.device, args.history_frames)
            target = torch.as_tensor(sample["action_chunk"], device=args.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = predict_chunk(model, action_head, batch)
                loss = F.l1_loss(pred[0], target) / args.grad_accumulation_steps
            loss.backward()
            accumulated += float(loss.item() * args.grad_accumulation_steps)
            accuracies.append(bin_accuracy(
                pred[0].detach().float().cpu().numpy(),
                target.detach().float().cpu().numpy(),
            ))
        trainable = list(lora_params) + list(action_head.parameters())
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        warmup_scale = min(1.0, step / max(args.warmup_steps, 1))
        optimizer.param_groups[0]["lr"] = args.learning_rate * warmup_scale
        optimizer.param_groups[1]["lr"] = args.head_lr * warmup_scale
        optimizer.step()
        train_acc = float(np.mean(accuracies)) if accuracies else 0.0
        running_loss += accumulated / args.grad_accumulation_steps
        record = {
            "step": step,
            "train_loss": accumulated / args.grad_accumulation_steps,
            "action_accuracy": train_acc,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "head_lr": optimizer.param_groups[1]["lr"],
            "elapsed_seconds": round(time.time() - started, 1),
        }
        if args.save_train_acc and train_acc > best_train_acc:
            best_train_acc = train_acc
            best_train_acc_step = step
            save_oft(model, action_head, processor, train_acc_dir, oft_meta)
            record["saved_best_train_acc"] = True
        if step % args.val_interval == 0 or step == args.max_steps:
            val_loss, val_acc = evaluate_l1(model, action_head, val_probe, processor, args.device, args.history_frames)
            record["val_loss"] = val_loss
            record["val_action_accuracy"] = val_acc
            record["mean_train_loss"] = running_loss / max(1, args.val_interval)
            running_loss = 0.0
            if val_loss < best_val - args.early_stop_delta:
                best_val = val_loss
                best_val_step = step
                stall = 0
                save_oft(model, action_head, processor, best_dir, oft_meta)
                record["saved_best"] = True
            else:
                stall += 1
                record["stall"] = stall
            print(
                f"step {step} train {record['train_loss']:.4f} acc {train_acc:.3f} "
                f"val {val_loss:.4f} val_acc {val_acc:.3f} best {best_val:.4f} stall {stall}",
                flush=True,
            )
            if args.early_stop_patience > 0 and stall >= args.early_stop_patience:
                print(f"early stop at step {step}", flush=True)
                if args.save_final:
                    save_oft(model, action_head, processor, final_dir, oft_meta)
                    record["saved_final"] = True
                log_file.write(json.dumps(record) + "\n")
                log_file.flush()
                log_file.close()
                _finish_oft(
                    args, model, best_dir, best_val, best_val_step,
                    train_acc_dir, best_train_acc, best_train_acc_step, final_dir,
                )
                return
        elif step % 10 == 0:
            print(f"step {step} train {record['train_loss']:.4f} acc {train_acc:.3f}", flush=True)
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

    if args.save_final:
        save_oft(model, action_head, processor, final_dir, oft_meta)
        print(f"final adapter saved at step {args.max_steps}: {final_dir}", flush=True)
    log_file.close()
    _finish_oft(
        args, model, best_dir, best_val, best_val_step,
        train_acc_dir, best_train_acc, best_train_acc_step, final_dir,
    )


def _finish_oft(
    args,
    model,
    best_dir: Path,
    best_val: float,
    best_val_step: int,
    train_acc_dir: Path,
    best_train_acc: float,
    best_train_acc_step: int,
    final_dir: Path,
) -> None:
    selection = {
        "best_val_loss": None if best_val == float("inf") else best_val,
        "best_val_loss_step": best_val_step,
        "best_train_action_accuracy": None if best_train_acc < 0 else best_train_acc,
        "best_train_action_accuracy_step": best_train_acc_step,
        "final_adapter": str(final_dir) if args.save_final and final_dir.exists() else None,
        "best_train_acc_adapter": str(train_acc_dir) if args.save_train_acc and train_acc_dir.exists() else None,
        "best_adapter": str(best_dir) if best_dir.exists() else None,
        "accuracy_note": "train/val action_accuracy is 256-bin match of continuous L1 predictions",
    }
    (args.output_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(f"best validation L1 {best_val:.4f} at step {best_val_step}: {best_dir}", flush=True)
    if args.save_train_acc:
        print(f"best train acc {best_train_acc:.3f} at step {best_train_acc_step}: {train_acc_dir}", flush=True)
    del model
    torch.cuda.empty_cache()
    if args.no_merge:
        print("skip merge (--no-merge)", flush=True)
        return
    if best_dir.exists():
        merge_oft(args.model, best_dir, args.merged_dir)
    if args.save_train_acc and train_acc_dir.exists():
        merge_oft(args.model, train_acc_dir, Path(str(args.merged_dir) + "-trainacc"))
    if args.save_final and final_dir.exists():
        merge_oft(args.model, final_dir, Path(str(args.merged_dir) + "-final"))


if __name__ == "__main__":
    main()
