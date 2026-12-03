"""Validate exactly the LoRA tensors the optimizer is supposed to update."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import torch


GRADIENT_POLICY = "all_selected_lora_each_step"


@dataclass(frozen=True)
class LoraParameterRef:
    name: str
    module_name: str
    kind: str
    group: str
    parameter: torch.nn.Parameter


def _group(module_name: str) -> str:
    segments = module_name.split(".")[-2:]
    if len(segments) == 2:
        family, projection = segments
        if family in {"self_attn", "cross_attn"} and projection in {"q_proj", "k_proj", "v_proj", "output_proj", "o_proj"}:
            return f"{family}.{('output_proj' if projection == 'o_proj' else projection)}"
        if family == "mlp" and projection in {"layer1", "layer2"}:
            return f"{family}.{projection}"
    return "other"


def collect_lora_gradient_targets(lora_modules, optimizer_param_groups) -> list[LoraParameterRef]:
    refs = [
        LoraParameterRef(f"{name}.{kind}.weight", name, kind, _group(name), getattr(module, kind).weight)
        for name, module in lora_modules
        for kind in ("lora_down", "lora_up")
    ]
    expected = {id(r.parameter): r for r in refs}
    actual = [id(p) for group in optimizer_param_groups for p in group["params"]]
    actual_set = set(actual)
    frozen = [r.name for r in refs if not r.parameter.requires_grad]
    if not refs or len(expected) != len(refs) or frozen or len(actual) != len(actual_set) or actual_set != set(expected):
        missing = [r.name for key, r in expected.items() if key not in actual_set]
        raise RuntimeError(
            "ANIMA_LORA_GRADIENT_TARGET_MISMATCH: "
            f"expected={len(refs)} distinct_expected={len(expected)} optimizer={len(actual)} "
            f"duplicates={len(actual)-len(actual_set)} foreign={len(actual_set - expected.keys())} "
            f"missing={len(missing)} {missing[:20]} frozen={len(frozen)} {frozen[:20]}"
        )
    return refs


def _batches(pairs: Iterable[tuple[LoraParameterRef, torch.Tensor]]):
    by_device = defaultdict(list)
    for ref, tensor in pairs:
        by_device[tensor.device].append((ref, tensor.detach()))
    return by_device.values()


def _names(refs):
    return ", ".join(f"{ref.name} ({ref.group})" for ref in refs[:20])


def validate_lora_gradients(targets, *, step: int, optimizer_type: str, collect_details: bool = False):
    missing = [ref for ref in targets if ref.parameter.grad is None]
    if missing:
        raise RuntimeError(
            f"ANIMA_LORA_GRADIENT_MISSING: step={step} optimizer={optimizer_type} "
            f"missing={len(missing)}/{len(targets)}: {_names(missing)}"
        )
    nonfinite = []
    zeros = 0
    groups = defaultdict(lambda: {"expected": 0, "present": 0, "missing": 0, "nonfinite": 0, "zero_grad_tensors": 0})
    for batch in _batches((ref, ref.parameter.grad) for ref in targets):
        finite = torch.stack([torch.isfinite(grad).all() for _, grad in batch])
        if not collect_details and bool(finite.all()):
            continue
        if collect_details:
            zero = torch.stack([grad.count_nonzero() == 0 for _, grad in batch])
            finite_flags, zero_flags = torch.stack((finite, zero)).tolist()
        else:
            finite_flags, zero_flags = finite.tolist(), [False] * len(batch)
        for (ref, _), is_finite, is_zero in zip(batch, finite_flags, zero_flags):
            if not is_finite:
                nonfinite.append(ref)
            if collect_details:
                counts = groups[ref.group]
                counts["expected"] += 1
                counts["present"] += 1
                counts["nonfinite"] += int(not is_finite)
                counts["zero_grad_tensors"] += int(is_zero)
                zeros += int(is_zero)
    if nonfinite:
        raise RuntimeError(
            f"ANIMA_LORA_GRADIENT_NONFINITE: step={step} optimizer={optimizer_type} "
            f"nonfinite={len(nonfinite)}/{len(targets)}: {_names(nonfinite)}"
        )
    return {
        "step": step,
        "expected": len(targets),
        "present": len(targets),
        "missing": 0,
        "nonfinite": 0,
        "zero_grad_tensors": zeros if collect_details else None,
        "groups": dict(sorted(groups.items())) if collect_details else None,
    }


def summarize_lora_up_weights(lora_modules):
    refs = [
        LoraParameterRef(f"{name}.lora_up.weight", name, "lora_up", _group(name), module.lora_up.weight)
        for name, module in lora_modules
    ]
    groups = defaultdict(lambda: {"zero": 0, "nonzero": 0})
    for batch in _batches((r, r.parameter) for r in refs):
        counts = torch.stack([weight.count_nonzero() for _, weight in batch]).tolist()
        for (ref, _), count in zip(batch, counts):
            groups[ref.group]["nonzero" if count else "zero"] += 1
    return {"total": len(refs), "groups": dict(sorted(groups.items()))}
