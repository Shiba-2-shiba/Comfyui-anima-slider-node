import sys
from types import ModuleType

import pytest
import torch
from torch import nn

from anima_slider_node import autograd_compat, lora_network, training


class LocalAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = {"untouched": True}
        self.method = "ck"
        self.function = self.detached

    @staticmethod
    def detached(q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(q.detach(), k.detach(), v.detach())


@pytest.fixture
def attention_api(monkeypatch):
    module = ModuleType("comfy.ldm.modules.attention")
    module.ComfyAttention = LocalAttention
    module.attention_pytorch = torch.nn.functional.scaled_dot_product_attention
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


class TinyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.comfy_attention = LocalAttention()
        for name in ("q_proj", "k_proj", "v_proj", "output_proj"):
            setattr(self, name, lora_network.LoRALinear(nn.Linear(4, 4), 2, 2))

    def forward(self, x):
        q, k, v = (proj(x).unsqueeze(1) for proj in (self.q_proj, self.k_proj, self.v_proj))
        return self.output_proj(self.comfy_attention.function(q, k, v).squeeze(1))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = TinyAttention()
        self.cross_attn = TinyAttention()

    def forward(self, x):
        return self.cross_attn(self.self_attn(x)) + x


def test_partial_lora_injection_restores_original_first_linear():
    model = nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 3))
    first, second = tuple(model)
    with pytest.raises(ValueError, match="rank must be positive"):
        lora_network.inject_lora_linear_modules(model, ["*"], [], 2, 2, reg_dims={"^1$": 0})
    assert model[0] is first and model[1] is second
    assert first.weight.requires_grad and second.weight.requires_grad


def test_checkpoint_entry_failure_restores_first_block(monkeypatch):
    root = nn.Module()
    root.diffusion_model = nn.Module()
    root.diffusion_model.blocks = nn.ModuleList([Block(), Block()])
    first = root.diffusion_model.blocks[0]
    original = first.forward
    make_wrapper = training._checkpoint_forward_wrapper

    def fail_second(forward):
        if forward.__self__ is not first:
            raise RuntimeError("second block")
        return make_wrapper(forward)

    monkeypatch.setattr(training, "_checkpoint_forward_wrapper", fail_second)
    with pytest.raises(RuntimeError, match="second block"):
        with training.gradient_checkpoint_diffusion_blocks(root, True):
            pass
    assert first.forward == original
    assert "forward" not in vars(first)


@pytest.mark.parametrize("blocks", [28, 40])
def test_scope_bypasses_detach_then_restores_backend(attention_api, blocks):
    torch.manual_seed(10)
    model = nn.Module()
    model.blocks = nn.ModuleList(Block() for _ in range(blocks))
    block = model.blocks[0]
    attention = block.self_attn.comfy_attention
    original, config = attention.function, attention.config
    x = torch.randn(2, 3, 4)
    block(x).square().sum().backward()
    assert block.self_attn.q_proj.lora_up.weight.grad is None
    block.zero_grad(set_to_none=True)
    with autograd_compat.training_attention_context(model, expected_block_count=blocks) as report:
        assert report["core_covered_sites"] == 2 * blocks
        block(x).square().sum().backward()
        originals = [(attn, attn.function) for attn in (b.self_attn.comfy_attention for b in model.blocks)]
        with autograd_compat.training_attention_context(model, expected_block_count=blocks):
            pass
        assert all(attn.function is func for attn, func in originals)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters() if p.requires_grad)
        assert block.self_attn.q_proj.lora_up.weight.grad.count_nonzero()
    assert report["restored"] is True
    assert attention.function is original and attention.config is config and attention.method == "ck"


def test_attention_middle_failure_restores_preceding_objects(attention_api, monkeypatch):
    class FailingAttention(LocalAttention):
        def __setattr__(self, name, value):
            if name == "method" and value == "pytorch":
                raise RuntimeError("install failed")
            super().__setattr__(name, value)

    model = nn.Module()
    model.blocks = nn.ModuleList([Block()])
    first = model.blocks[0].self_attn.comfy_attention
    model.blocks[0].cross_attn.comfy_attention = failing = FailingAttention()
    saved = first.function, failing.function
    with pytest.raises(RuntimeError, match="install failed"):
        with autograd_compat.training_attention_context(model, expected_block_count=1):
            pass
    assert first.function is saved[0] and first.method == "ck"
    assert failing.function is saved[1] and failing.method == "ck"


def test_checkpoint_recomputes_each_branch_with_its_original_multiplier(attention_api):
    torch.manual_seed(12)
    root = nn.Module()
    root.diffusion_model = nn.Module()
    root.diffusion_model.blocks = nn.ModuleList([Block()])
    block = root.diffusion_model.blocks[0]
    for m in block.modules():
        if isinstance(m, lora_network.LoRALinear):
            nn.init.normal_(m.lora_up.weight, std=0.1)
    x = torch.randn(2, 3, 4)

    def run(checkpoint):
        block.zero_grad(set_to_none=True)
        with autograd_compat.training_attention_context(root.diffusion_model, expected_block_count=1):
            with training.gradient_checkpoint_diffusion_blocks(root, checkpoint):
                with lora_network.lora_multiplier(block, 1.0):
                    plus = block(x)
                with lora_network.lora_multiplier(block, -1.0):
                    minus = block(x * 2)
                loss = plus.square().mean() + 2 * minus.square().mean()
                loss.backward()
        grads = {n: p.grad.clone() for n, p in block.named_parameters() if p.requires_grad}
        return plus.detach(), minus.detach(), loss.detach(), grads

    eager, ckpt = run(False), run(True)
    for a, b in zip(eager[:3], ckpt[:3]):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    for name in eager[3]:
        torch.testing.assert_close(eager[3][name], ckpt[3][name], atol=1e-6, rtol=1e-5)
    assert all(m.multiplier == 1.0 and m.enabled for m in block.modules() if isinstance(m, lora_network.LoRALinear))


def test_attention_restores_after_interrupt_and_does_not_touch_other_models(attention_api):
    root = nn.Module()
    root.blocks = nn.ModuleList([Block()])
    other = Block().self_attn.comfy_attention
    saved = root.blocks[0].self_attn.comfy_attention.function
    with pytest.raises(KeyboardInterrupt):
        with autograd_compat.training_attention_context(root, expected_block_count=1):
            assert root.blocks[0].self_attn.comfy_attention.function is attention_api.attention_pytorch
            assert other.method == "ck"
            raise KeyboardInterrupt()
    assert root.blocks[0].self_attn.comfy_attention.function is saved


def test_missing_core_site_never_alters_other_sites(attention_api):
    root = nn.Module()
    root.blocks = nn.ModuleList([Block()])
    site = root.blocks[0].self_attn.comfy_attention
    del root.blocks[0].cross_attn.comfy_attention
    with pytest.raises(RuntimeError, match="ATTENTION_UNSUPPORTED.*blocks.0.cross_attn"):
        with autograd_compat.training_attention_context(root, expected_block_count=1):
            pass
    assert site.method == "ck"


def test_active_override_is_rejected_before_model_apply(attention_api, monkeypatch):
    from types import SimpleNamespace
    from anima_slider_node import anima_forward

    root = nn.Module()
    root.blocks = nn.ModuleList([Block()])
    calls = []
    options = {"optimized_attention_override": lambda *_: None}
    monkeypatch.setattr(anima_forward, "condition_to_model_kwargs", lambda *a, **k: {"transformer_options": options})
    model = SimpleNamespace(
        diffusion_model=root, get_dtype_inference=lambda: torch.float32,
        apply_model=lambda *a, **k: calls.append(k["transformer_options"]),
    )
    with autograd_compat.training_attention_context(root, expected_block_count=1):
        with pytest.raises(RuntimeError, match="ATTENTION_OVERRIDE_UNSUPPORTED"):
            anima_forward.apply_model_with_condition(SimpleNamespace(model=model), torch.ones(1), torch.ones(1), None)
    assert not calls
    assert "optimized_attention_override" in options


@pytest.mark.parametrize("primary", [False, True])
def test_failed_attention_restore_does_not_skip_other_targets(attention_api, primary):
    class Unrestorable(LocalAttention):
        def __setattr__(self, name, value):
            if name == "method" and getattr(self, "method", None) == "pytorch" and value == "ck":
                raise RuntimeError("cannot restore method")
            super().__setattr__(name, value)

    root = nn.Module()
    root.blocks = nn.ModuleList([Block()])
    first = root.blocks[0].self_attn.comfy_attention
    root.blocks[0].cross_attn.comfy_attention = broken = Unrestorable()
    original = broken.function
    message = "body failure" if primary else "ANIMA_TRAINING_ATTENTION_RESTORE_FAILED"
    with pytest.raises(RuntimeError, match=message):
        with autograd_compat.training_attention_context(root, expected_block_count=1) as report:
            if primary:
                raise RuntimeError("body failure")
    assert first.method == "ck" and broken.function is original
    assert not report["restored"]


def test_frozen_ops_nested_scope_survives_inner_exit_for_recompute():
    from anima_slider_node import anima_forward

    module = nn.Linear(3, 3).requires_grad_(False)
    original = module.forward
    with anima_forward.safe_frozen_model_ops(module):
        wrapped = module.forward
        with anima_forward.safe_frozen_model_ops(module):
            torch.testing.assert_close(module(torch.ones(1, 3)), original(torch.ones(1, 3)))
        assert module.forward is wrapped
    assert module.forward == original and "forward" not in vars(module)
