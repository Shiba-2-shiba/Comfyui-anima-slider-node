from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from pathlib import Path
import re
from typing import Any, Literal

import yaml


Action = Literal["erase", "enhance"]


@dataclass(frozen=True)
class PromptSettings:
    target: str
    positive: str
    unconditional: str
    neutral: str
    guidance_scale: float = 1.0
    action: Action = "enhance"
    width: int = 1024
    height: int = 1024
    batch_size: int = 1
    anchor: str | None = None
    anchor_weight: float = 0.0


def _prompt_from_dict(data: dict[str, Any]) -> PromptSettings:
    if "target" not in data:
        raise ValueError("target must be specified")
    target = str(data["target"])
    action = data.get("action", "enhance")
    if action not in {"erase", "enhance"}:
        raise ValueError(f"Unsupported prompt action: {action!r}")
    anchor = data.get("anchor")
    if "anchor" in data and (not isinstance(anchor, str) or not anchor.strip()):
        raise ValueError("anchor must be a single nonblank string when specified")
    anchor_weight = data.get("anchor_weight", 0.0)
    if isinstance(anchor_weight, bool) or not isinstance(anchor_weight, Real):
        raise ValueError("anchor_weight must be a finite non-negative number")
    try:
        anchor_weight = float(anchor_weight)
    except (ValueError, OverflowError) as exc:
        raise ValueError("anchor_weight must be a finite non-negative number") from exc
    if not math.isfinite(anchor_weight) or anchor_weight < 0:
        raise ValueError("anchor_weight must be a finite non-negative number")
    if anchor_weight > 0 and anchor is None:
        raise ValueError("positive anchor_weight requires an anchor prompt")
    return PromptSettings(
        target=target,
        positive=str(data.get("positive", target)),
        unconditional=str(data.get("unconditional", "")),
        neutral=str(data.get("neutral", target)),
        guidance_scale=float(data.get("guidance_scale", 1.0)),
        action=action,
        width=int(data.get("width", 1024)),
        height=int(data.get("height", 1024)),
        batch_size=int(data.get("batch_size", 1)),
        anchor=anchor,
        anchor_weight=anchor_weight,
    )


def load_prompts_from_yaml(path: str | Path) -> list[PromptSettings]:
    with open(path, "r", encoding="utf-8") as handle:
        prompts = yaml.safe_load(handle)
    if not prompts:
        raise ValueError("prompts file is empty")
    if not isinstance(prompts, list):
        raise ValueError("prompts file must contain a YAML list")
    return [_prompt_from_dict(prompt) for prompt in prompts]


def resolve_training_resolution(
    prompts: list[PromptSettings],
    prompt_indices: list[int],
    width: int,
    height: int,
) -> tuple[int, int]:
    if width < 0 or height < 0:
        raise ValueError("width/height must be non-negative")
    if width > 0 and height > 0:
        return width, height
    if not prompt_indices:
        raise ValueError("prompt_indices must not be empty")

    selected = []
    for index in prompt_indices:
        if index < 0 or index >= len(prompts):
            raise ValueError(f"prompt_indices contains out-of-range index: {index}; prompt count is {len(prompts)}")
        selected.append(prompts[index])

    resolved_width = width or selected[0].width
    resolved_height = height or selected[0].height
    if width == 0 or height == 0:
        mismatched = [
            f"{index}:{prompt.width}x{prompt.height}"
            for index, prompt in zip(prompt_indices, selected)
            if (width == 0 and prompt.width != resolved_width) or (height == 0 and prompt.height != resolved_height)
        ]
        if mismatched:
            raise ValueError(
                "Selected prompt YAML resolutions differ; set node width/height explicitly. "
                f"Resolved base is {resolved_width}x{resolved_height}, mismatches: {', '.join(mismatched)}"
            )
    return resolved_width, resolved_height


def validate_prompts(prompts: list[PromptSettings], allow_unsafe_age_terms: bool = False) -> list[str]:
    errors = []
    unsafe_age_terms = {
        "child",
        "teen",
        "minor",
        "schoolgirl",
        "schoolboy",
        "young girl",
        "young boy",
        "student",
        "school uniform",
    }
    for index, prompt in enumerate(prompts):
        if prompt.width <= 0 or prompt.height <= 0:
            errors.append(f"prompt {index}: width/height must be positive")
        if prompt.batch_size <= 0:
            errors.append(f"prompt {index}: batch_size must be positive")
        texts = [prompt.target, prompt.positive, prompt.unconditional, prompt.neutral]
        if prompt.anchor is not None:
            texts.append(prompt.anchor)
        joined = " ".join(texts).lower()
        matched = sorted(
            term
            for term in unsafe_age_terms
            if re.search(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", joined)
        )
        if matched and not allow_unsafe_age_terms:
            errors.append(f"prompt {index}: unsafe age term(s) found: {', '.join(matched)}")
    return errors
