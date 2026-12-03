import pytest
import torch
from torch import nn

from anima_slider_node import gradient_validation as guard, lora_network


def setup_lora():
    lora = lora_network.LoRALinear(nn.Linear(3, 2), rank=2, alpha=2)
    named_modules = [("blocks.0.self_attn.q_proj", lora)]
    group = {"params": [lora.lora_up.weight, lora.lora_down.weight], "lr": 0.0}
    return lora, named_modules, group


def test_initial_zero_grad_is_present_even_at_zero_lr():
    lora, modules, group = setup_lora()
    lora(torch.ones(2, 3)).sum().backward()
    refs = guard.collect_lora_gradient_targets(modules, [group])
    result = guard.validate_lora_gradients(refs, step=1, optimizer_type="adamw", collect_details=True)
    assert result["expected"] == result["present"] == 2
    assert result["zero_grad_tensors"] == 1
    assert result["groups"]["self_attn.q_proj"]["zero_grad_tensors"] == 1


def test_missing_grad_is_not_hidden_by_other_active_gradients():
    lora, modules, group = setup_lora()
    lora(torch.ones(2, 3)).sum().backward()
    lora.lora_down.weight.grad = None
    refs = guard.collect_lora_gradient_targets(modules, [group])
    with pytest.raises(RuntimeError, match=r"ANIMA_LORA_GRADIENT_MISSING.*step=2.*self_attn.q_proj.lora_down"):
        guard.validate_lora_gradients(refs, step=2, optimizer_type="qpola")


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_nonfinite_grad_is_rejected(bad):
    lora, modules, group = setup_lora()
    lora(torch.ones(2, 3)).sum().backward()
    lora.lora_up.weight.grad[0, 0] = bad
    refs = guard.collect_lora_gradient_targets(modules, [group])
    with pytest.raises(RuntimeError, match="ANIMA_LORA_GRADIENT_NONFINITE.*q_proj.lora_up"):
        guard.validate_lora_gradients(refs, step=1, optimizer_type="adamw")


@pytest.mark.parametrize("case", ["missing", "duplicate", "foreign", "frozen"])
def test_malformed_optimizer_target_set_is_rejected(case):
    lora, modules, group = setup_lora()
    if case == "missing":
        group["params"].pop()
    elif case == "duplicate":
        group["params"].append(lora.lora_up.weight)
    elif case == "foreign":
        group["params"].append(nn.Parameter(torch.ones(1)))
    else:
        lora.lora_up.weight.requires_grad_(False)
    with pytest.raises(RuntimeError, match="ANIMA_LORA_GRADIENT_TARGET_MISMATCH"):
        guard.collect_lora_gradient_targets(modules, [group])
