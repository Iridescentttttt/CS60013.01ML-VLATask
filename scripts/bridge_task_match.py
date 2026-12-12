"""Label Bridge instructions by how close they are to the two eval tasks."""

from __future__ import annotations

try:
    from scripts.bridge_filters import classify_instruction
except ModuleNotFoundError:
    from bridge_filters import classify_instruction

EVAL_T1 = "put the spoon on the towel"
EVAL_T2 = "put eggplant into yellow basket"

WEIGHTS = {
    "exact_t1": 4.0,
    "exact_t2": 4.0,
    "near_t1": 2.0,
    "near_t2": 2.0,
    "skill_surface": 1.0,
    "skill_container": 1.0,
}


def normalize_instruction(text: str) -> str:
    return " ".join((text or "").lower().strip().split())


def _has_phrase(padded: str, phrases: tuple[str, ...]) -> bool:
    return any(phrase in padded for phrase in phrases)


def match_level(instruction: str) -> str:
    text = normalize_instruction(instruction)
    if not text:
        return "drop"
    padded = f" {text} "
    has_on = _has_phrase(padded, (" on ", " onto ", " on top of "))
    has_in = _has_phrase(padded, (" in ", " into ", " inside "))
    spoon = "spoon" in text
    towel = "towel" in text
    eggplant = "eggplant" in text
    basket = "basket" in text

    if spoon and towel and has_on:
        return "exact_t1"
    if eggplant and basket and has_in:
        return "exact_t2"
    if spoon and towel:
        return "near_t1"
    if eggplant and has_in:
        return "near_t2"
    if basket and has_in:
        return "near_t2"

    category = classify_instruction(text)
    if category == "on_surface":
        return "skill_surface"
    if category == "in_container":
        return "skill_container"
    return "drop"


def keep_for_training(level: str) -> bool:
    return level in WEIGHTS


def keep_from_remote_scan(level: str) -> bool:
    """Remote shards are only worth downloading if they add task-like demos."""
    return level in {"exact_t1", "exact_t2", "near_t1", "near_t2"}


def weight_for(level: str) -> float:
    return WEIGHTS.get(level, 0.0)


def canonical_instruction(instruction: str, level: str) -> str:
    if level == "exact_t1":
        return EVAL_T1
    if level == "exact_t2":
        return EVAL_T2
    return normalize_instruction(instruction)


def annotate(instruction: str) -> dict:
    level = match_level(instruction)
    return {
        "match_level": level,
        "weight": weight_for(level),
        "canonical_instruction": canonical_instruction(instruction, level),
        "category": classify_instruction(instruction),
    }
