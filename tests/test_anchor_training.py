"""CPU behavioral checks for anchor loss, signed checkpoint backward and no-op paths."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from anima_slider_node import lora_network, training


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = lora_network.LoRALinear(nn.Linear(3, 3), rank=2, alpha=2)
        with torch.no_grad():
            self.proj.lora_up.weight.fill_(0.15)
        self.calls = []

    def forward(self, x):
        self.calls.append((self.proj.enabled, self.proj.multiplier, torch.is_grad_enabled()))
        return self.proj(x).tanh()


def setup():
    torch.manual_seed(8)
    model = nn.Module()
    model.diffusion_model = nn.Module()
    model.diffusion_model.blocks = nn.ModuleList([Block()])
    patcher = SimpleNamespace(model=model, load_device="cpu")
    record = SimpleNamespace(prompt_index=0, batch_size=1, action="enhance", guidance_scale=1.0,
                             anchor_weight=0.7, conds=dict(target=0.1, positive=0.8, unconditional=-0.4,
                                                          neutral=0.1, anchor=-0.8))
    return patcher, record


def install_boundary(monkeypatch, observations=None):
    monkeypatch.setattr(training.anima_forward, "model_forward_dtype", lambda _: torch.float32)
    def noise(_patcher, **kw):
        return torch.randn(2, 3, generator=torch.Generator().manual_seed(kw["seed"]))
    monkeypatch.setattr(training.anima_forward, "make_random_latent", noise)
    monkeypatch.setattr(training, "target_trajectory_latent", lambda p, noise, sigmas, **kw: noise.detach())
    def forward(patcher, latent, sigma, cond):
        if observations is not None:
            observations.append((id(latent), id(sigma), cond, torch.is_grad_enabled(),
                                 patcher.model.diffusion_model.blocks[0].proj.enabled))
        return patcher.model.diffusion_model.blocks[0](latent + cond)
    monkeypatch.setattr(training, "forward_role", forward)


def run(patcher, record, **kwargs):
    options = dict(width=16, height=16, seed=32, sigmas=torch.tensor([1.0, 0.5, 0.0]),
                   step_index=1, eta=0.4, loss_weighting_scheme="none", train=True,
                   direction_loss="bidirectional", teacher_norm_reference="none", anchor_strength=0.6)
    options.update(kwargs)
    return training.flow_loss_for_record(patcher, record, **options)


def parameters(model):
    return lora_network.lora_parameters(model)


@pytest.mark.parametrize("direction", ["enhance_only", "bidirectional"])
@pytest.mark.parametrize("action", ["enhance", "erase"])
@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("weighting,normalization", [("none", "none"), ("sigma_sqrt", "neutral")])
def test_anchor_gradients_match_independent_signed_reference(monkeypatch, direction, action, checkpoint, weighting, normalization):
    observations = []
    install_boundary(monkeypatch, observations)
    patcher, record = setup()
    record.action = action
    reference = deepcopy(patcher.model)
    x = torch.randn(2, 3, generator=torch.Generator().manual_seed(32))
    signs = [1] if direction == "enhance_only" else [1, -1]
    ref_block = reference.diffusion_model.blocks[0]
    with torch.no_grad(), lora_network.lora_enabled(reference, False):
        base = ref_block(x + record.conds["target"])
        delta = ref_block(x + record.conds["positive"]) - ref_block(x + record.conds["unconditional"])
        anchor_base = ref_block(x + record.conds["anchor"])
    slider, anchor = 0.0, 0.0
    for sign in signs:
        target_sign = (-1 if action == "erase" else 1) if direction == "enhance_only" else sign
        teacher = base + target_sign * 0.4 * delta
        if normalization == "neutral":
            teacher = teacher * (base.norm(dim=1, keepdim=True) / teacher.norm(dim=1, keepdim=True))
        with lora_network.lora_multiplier(reference, sign):
            sl = F.mse_loss(ref_block(x + record.conds["target"]), teacher) / len(signs)
            sl = sl * (4.0 if weighting == "sigma_sqrt" else 1.0)
            al = F.mse_loss(ref_block(x + record.conds["anchor"]), anchor_base) / len(signs)
            (sl + 0.6 * 0.7 * al).backward()
        slider += sl.item()
        anchor += al.item()
    with training.gradient_checkpoint_diffusion_blocks(patcher.model, checkpoint):
        loss, info = run(patcher, record, direction_loss=direction,
                         loss_weighting_scheme=weighting, teacher_norm_reference=normalization)
    assert not loss.requires_grad  # Active training already did sequential backward.
    assert info["backward_performed"] is True
    assert info["slider_loss"] == pytest.approx(slider)
    assert info["anchor_loss"] == pytest.approx(anchor)
    assert info["weighted_anchor_loss"] == pytest.approx(0.42 * anchor)
    assert loss.item() == pytest.approx(slider + 0.42 * anchor)
    assert info["anchor_teacher_evaluations"] == 1
    assert info["anchor_backward_passes"] == len(signs)
    for actual, expected in zip(parameters(patcher.model), parameters(reference)):
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-6, rtol=1e-5)
    assert patcher.model.diffusion_model.blocks[0].proj.base.weight.grad is None
    assert patcher.model.diffusion_model.blocks[0].proj.base.bias.grad is None
    assert len({row[0] for row in observations}) == len({row[1] for row in observations}) == 1
    anchor_teacher = [row for row in observations if row[2] == record.conds["anchor"] and not row[4]]
    assert len(anchor_teacher) == 1 and anchor_teacher[0][3] is False
    signed_calls = [(enabled, sign) for enabled, sign, grad in patcher.model.diffusion_model.blocks[0].calls if grad]
    repeats = 4 if checkpoint else 2  # slider + anchor, each checkpointed graph recomputes
    assert signed_calls == [(True, sign) for sign in signs for _ in range(repeats)]


@pytest.mark.parametrize("off", ["global_zero", "record_zero", "legacy"])
def test_disabled_anchor_preserves_loss_gradients_rng_and_call_count(monkeypatch, off):
    observations = []
    install_boundary(monkeypatch, observations)
    patcher, record = setup()
    legacy_model = deepcopy(patcher.model)
    legacy_record = deepcopy(record)
    del legacy_record.anchor_weight
    legacy_record.conds.pop("anchor")
    before_rng = torch.get_rng_state().clone()
    baseline, _ = run(SimpleNamespace(model=legacy_model, load_device="cpu"), legacy_record)
    baseline.backward()
    baseline_calls = len(observations)
    observations.clear()
    strength = 0.6
    if off == "global_zero":
        strength = 0.0
    elif off == "record_zero":
        record.anchor_weight = 0.0
    else:
        del record.anchor_weight
        record.conds.pop("anchor")
    actual, info = run(patcher, record, anchor_strength=strength)
    assert not info.get("backward_performed", False)
    actual.backward()
    assert torch.equal(actual, baseline)
    assert len(observations) == baseline_calls == 6
    assert torch.equal(before_rng, torch.get_rng_state())
    for current, old in zip(parameters(patcher.model), parameters(legacy_model)):
        assert torch.equal(current.grad, old.grad)


def test_active_anchor_evaluation_is_additive_without_gradients(monkeypatch):
    install_boundary(monkeypatch)
    patcher, record = setup()
    loss, info = run(patcher, record, train=False)
    assert not loss.requires_grad
    assert info["anchor_active"]
    assert not info["backward_performed"]
    assert info["anchor_backward_passes"] == 0
    assert loss.item() == pytest.approx(info["slider_loss"] + info["weighted_anchor_loss"])
    assert all(p.grad is None for p in parameters(patcher.model))


@pytest.mark.parametrize("strength", [-1, float("nan"), float("inf"), True])
def test_invalid_global_strength_rejected_before_model_work(monkeypatch, strength):
    install_boundary(monkeypatch)
    patcher, record = setup()
    with pytest.raises(ValueError, match="anchor_strength"):
        run(patcher, record, anchor_strength=strength)
    assert patcher.model.diffusion_model.blocks[0].calls == []


def test_missing_active_condition_fails_loudly_before_model_work(monkeypatch):
    install_boundary(monkeypatch)
    patcher, record = setup()
    record.conds.pop("anchor")
    with pytest.raises(ValueError, match="anchor"):
        run(patcher, record)
    assert patcher.model.diffusion_model.blocks[0].calls == []


def test_multiplier_restored_after_anchor_failure(monkeypatch):
    install_boundary(monkeypatch)
    patcher, record = setup()
    module = patcher.model.diffusion_model.blocks[0].proj
    original = training.forward_role
    def fail(p, x, t, cond):
        if torch.is_grad_enabled() and cond == record.conds["anchor"]:
            raise RuntimeError("anchor failure")
        return original(p, x, t, cond)
    monkeypatch.setattr(training, "forward_role", fail)
    with pytest.raises(RuntimeError, match="anchor failure"):
        run(patcher, record)
    assert module.multiplier == 1.0
    assert module.enabled


def test_anchor_training_steps_optimizer_once_and_restores_base(monkeypatch):
    """Exercise the real trainer with tiny blocks and fake external Comfy loading."""
    import sys
    from dataclasses import fields
    from types import ModuleType
    from anima_slider_node.conditioning import AnimaCond, AnimaPromptConds

    install_boundary(monkeypatch)
    patcher, _ = setup()
    block = patcher.model.diffusion_model.blocks[0]
    block.proj = nn.Linear(3, 3)
    original = block.proj
    patcher.model.diffusion_model.blocks.extend(nn.Identity() for _ in range(27))
    patcher.model.model_config = SimpleNamespace(unet_config={"image_model": "anima", "num_blocks": 28})
    cleanup = []
    patcher.pre_run = lambda: None
    patcher.cleanup = lambda: cleanup.append(True)
    source = SimpleNamespace(clone=lambda: patcher)
    fake_management = ModuleType("comfy.model_management")
    fake_management.load_models_gpu = lambda *_a, **_kw: None
    fake_comfy = ModuleType("comfy")
    fake_comfy.model_management = fake_management
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_management)
    monkeypatch.setattr(training.anima_forward, "sigmas_for_steps", lambda *a, **kw: torch.tensor([1., 0.7, 0.3, 0.]))
    monkeypatch.setattr(training.anima_forward, "latent_shape_for_resolution", lambda *a, **kw: (1, 1, 2, 3))
    monkeypatch.setattr(training.anima_forward, "maybe_precompute_anima_text_adapter", lambda p, c: (c, False))
    values = dict(target=0.1, positive=0.8, unconditional=-0.4, neutral=0.1, anchor=-0.8)
    record = AnimaPromptConds(0, "enhance", 1.0, 16, 16, 1, {k: str(v) for k,v in values.items()},
                             {k: AnimaCond(torch.tensor(v), None, {}) for k,v in values.items()}, 0.7)
    monkeypatch.setattr(training, "forward_role", lambda p, x, t, c: p.model.diffusion_model.blocks[0](x + c.cond))
    optimizers = []
    class CountingSGD(torch.optim.SGD):
        def __init__(self, params, **kw):
            super().__init__(params, **kw)
            self.steps = 0
        def step(self, *args, **kwargs):
            self.steps += 1
            return super().step(*args, **kwargs)
    def build(params, **kwargs):
        optimizer = CountingSGD(params, lr=0.01)
        optimizers.append(optimizer)
        return optimizer, {"type": "cpu_test_sgd"}
    monkeypatch.setattr(training, "build_optimizer", build)
    request = training.TrainRequest(
        prompt_indices=[0], eval_prompt_indices=[0], steps=3, lr=0.01, rank=2, alpha=2,
        width=16, height=16, num_inference_steps=3, scheduler_name="simple", timestep_sampling="mid",
        sigmoid_scale=1., discrete_flow_shift=1., loss_weighting_scheme="none", direction_loss="bidirectional",
        teacher_guidance_scale=1., teacher_norm_reference="none", min_step_index=None, max_step_index=None,
        eval_step_indices=None, eta=.4, seed=32, eval_seed=32, vary_seed=False,
        include_patterns=["model.diffusion_model.blocks.0.proj"], exclude_patterns=[], reg_dims={}, reg_lrs={},
        model_residency="dynamic", gradient_checkpointing=True, skip_initial_eval=False, skip_final_eval=False,
        anchor_strength=.6)
    before = original.weight.detach().clone()
    state, report = training.train_lora_from_records(source, [record], request)
    assert optimizers[0].steps == 3
    assert report["effective_anchor_records"] == 1
    assert report["anchor_strength"] == .6
    assert len(report["step_records"]) == 3
    assert all(entry["backward_performed"] and entry["anchor_backward_passes"] == 2 for entry in report["step_records"])
    assert report["step_records"][-1]["anchor_loss"] > 0
    assert report["initial_eval"]["details"][0]["anchor_active"]
    assert report["final_eval"]["details"][0]["anchor_backward_passes"] == 0
    assert any(torch.count_nonzero(value) for key, value in state.items() if "lora_up" in key)
    assert torch.equal(original.weight, before)
    assert original.weight.grad is None
    assert block.proj is original
    assert cleanup == [True]
    assert {field.name: field.default for field in fields(training.TrainRequest)}["anchor_strength"] == 1.0


@pytest.mark.parametrize("field", ["anchor_strength", "anchor_weight"])
def test_overflowing_weight_rejected_as_configuration_error(monkeypatch, field):
    install_boundary(monkeypatch)
    patcher, record = setup()
    options = {}
    if field == "anchor_strength":
        options[field] = 10 ** 400
    else:
        record.anchor_weight = 10 ** 400
    with pytest.raises(ValueError, match=field):
        run(patcher, record, **options)


def test_bidirectional_raw_loss_report_is_mean_of_both_directions(monkeypatch):
    install_boundary(monkeypatch)
    patcher, record = setup()
    _, info = run(patcher, record)
    assert info["raw_loss"] == pytest.approx((info["enhance_raw_loss"] + info["erase_raw_loss"]) / 2)


def test_anchor_checkpoint_gradients_with_autograd_safe_rope(monkeypatch):
    from tests.autograd_fixtures import TinyBlock, TinyRootModel, install_fake_kitchen
    ck = install_fake_kitchen(monkeypatch)
    install_boundary(monkeypatch)
    generator = torch.Generator().manual_seed(40)
    angles = torch.randn(1, 3, 1, 4, generator=generator)
    c, s = angles.cos(), angles.sin()
    freqs = torch.stack((c, -s, s, c), -1).reshape(1, 3, 1, 4, 2, 2)
    scale = torch.linspace(.7, 1.3, 8)
    _, record = setup()
    root = TinyRootModel(TinyBlock(ck, freqs, scale))
    with torch.no_grad():
        root.diffusion_model.blocks[0].proj.lora_up.weight.fill_(.01)
    # Modules include an external backend reference; copy model state only.
    cp_root = TinyRootModel(TinyBlock(ck, freqs, scale))
    cp_root.load_state_dict(root.state_dict())
    x = torch.randn(1, 3, 16, generator=generator)
    monkeypatch.setattr(training.anima_forward, "make_random_latent", lambda *a, **kw: x.clone())
    with training.autograd_safe_comfy_kitchen_rope(True):
        no_cp, no_info = run(SimpleNamespace(model=root, load_device="cpu"), record)
        with training.gradient_checkpoint_diffusion_blocks(cp_root, True):
            cp, cp_info = run(SimpleNamespace(model=cp_root, load_device="cpu"), record)
    torch.testing.assert_close(cp, no_cp)
    assert cp_info["anchor_backward_passes"] == no_info["anchor_backward_passes"] == 2
    for actual, expected in zip(parameters(cp_root), parameters(root)):
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-6, rtol=1e-5)
    assert cp_root.diffusion_model.blocks[0].proj.base.weight.grad is None
