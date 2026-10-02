from __future__ import annotations

import inspect
import json
import sys
import types
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from anima_slider_node import conditioning, prompt_util
from test_qpola_node_schema import _import_nodes_module


class RecordingClip:
    """Small encoder whose calls consume RNG, so disabled paths are observable."""

    def __init__(self):
        self.texts = []

    def tokenize(self, text):
        self.texts.append(text)
        return text

    def encode_from_tokens(self, tokens, *, return_pooled, return_dict):
        assert return_pooled and return_dict
        return {"cond": torch.rand(1, 2, 3)}


def _prompt(**kwargs):
    return prompt_util._prompt_from_dict({"target": "adult woman portrait", **kwargs})


def test_legacy_yaml_and_positional_constructors_keep_defaults(tmp_path):
    path = tmp_path / "legacy.yaml"
    path.write_text("- target: adult woman portrait\n", encoding="utf-8")
    prompt = prompt_util.load_prompts_from_yaml(path)[0]
    assert prompt.anchor is None
    assert prompt.anchor_weight == 0.0
    assert prompt.positive == prompt.neutral == prompt.target
    assert prompt.unconditional == ""
    positional = prompt_util.PromptSettings("target", "positive", "", "neutral", 2.0, "erase", 512, 768, 2)
    assert positional.anchor is None
    assert positional.anchor_weight == 0.0
    record = conditioning.AnimaPromptConds(0, "erase", 2.0, 512, 768, 2, {}, {})
    assert record.anchor_weight == 0.0


@pytest.mark.parametrize("weight", [0, 0.0, 0.5, 2])
def test_valid_single_anchor_and_numerical_weight_are_preserved(weight):
    prompt = _prompt(anchor="adult man portrait", anchor_weight=weight)
    assert prompt.anchor == "adult man portrait"
    assert prompt.anchor_weight == weight
    assert isinstance(prompt.anchor_weight, float)


def test_anchor_without_weight_is_disabled():
    assert _prompt(anchor="adult man portrait").anchor_weight == 0.0


@pytest.mark.parametrize("anchor", [None, "", " \n\t", 1, True, [], ["adult man"], {"text": "adult man"}])
def test_malformed_or_blank_anchor_is_rejected_even_at_zero_weight(anchor):
    with pytest.raises(ValueError, match="anchor"):
        _prompt(anchor=anchor, anchor_weight=0.0)


@pytest.mark.parametrize("weight", [None, True, False, [], {}, "0.5", float("nan"), float("inf"), -float("inf"), -0.1])
def test_invalid_anchor_weight_is_rejected(weight):
    with pytest.raises(ValueError, match="anchor_weight"):
        _prompt(anchor="adult man portrait", anchor_weight=weight)


def test_positive_anchor_weight_requires_anchor():
    with pytest.raises(ValueError, match="anchor"):
        _prompt(anchor_weight=0.5)


def test_anchor_is_included_in_existing_age_safety_check():
    prompt = _prompt(anchor="schoolboy portrait")
    assert any("schoolboy" in error for error in prompt_util.validate_prompts([prompt]))
    assert prompt_util.validate_prompts([prompt], allow_unsafe_age_terms=True) == []


@pytest.mark.parametrize("strength, weight", [(0.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
def test_disabled_anchor_has_exact_legacy_encodings_and_rng(strength, weight):
    torch.manual_seed(882)
    legacy_clip = RecordingClip()
    legacy = conditioning.encode_prompt_condition_set(legacy_clip, _prompt(), 0)
    legacy_rng = torch.random.get_rng_state().clone()
    torch.manual_seed(882)
    anchor_clip = RecordingClip()
    record = conditioning.encode_prompt_condition_set(
        anchor_clip, _prompt(anchor="adult man portrait", anchor_weight=weight), 0,
        anchor_strength=strength,
    )
    assert anchor_clip.texts == legacy_clip.texts
    assert tuple(record.conds) == conditioning.CONDITION_ROLES
    assert record.texts == legacy.texts
    assert torch.equal(torch.random.get_rng_state(), legacy_rng)
    for role in conditioning.CONDITION_ROLES:
        assert torch.equal(record.conds[role].cond, legacy.conds[role].cond)


def test_active_anchor_is_encoded_once_and_record_weight_is_not_global_scaled():
    clip = RecordingClip()
    prompt = _prompt(anchor="adult man portrait", anchor_weight=0.25)
    record = conditioning.encode_prompt_condition_set(clip, prompt, 4, anchor_strength=3.0)
    assert conditioning.CONDITION_ROLES == ("target", "positive", "unconditional", "neutral")
    assert clip.texts == [prompt.target, prompt.positive, prompt.unconditional, prompt.neutral, prompt.anchor]
    assert record.texts["anchor"] == prompt.anchor
    assert tuple(record.conds) == (*conditioning.CONDITION_ROLES, "anchor")
    assert record.anchor_weight == 0.25
    assert record.prompt_index == 4
    assert not record.conds["anchor"].cond.requires_grad
    assert record.conds["anchor"].cond.device.type == "cpu"


def test_condition_collection_defaults_to_one_and_forwards_explicit_zero():
    prompt = _prompt(anchor="adult man portrait", anchor_weight=0.25)
    assert "anchor" in conditioning.encode_prompt_conditions(RecordingClip(), [prompt])[0].conds
    disabled = conditioning.encode_prompt_conditions(RecordingClip(), [prompt], anchor_strength=0.0)
    assert "anchor" not in disabled[0].conds


def test_explicit_anchor_role_cannot_bypass_disabled_anchor():
    record = conditioning.encode_prompt_condition_set(
        RecordingClip(), _prompt(anchor="adult man", anchor_weight=1.0), 0,
        roles=("target", "anchor"), anchor_strength=0.0,
    )
    assert tuple(record.conds) == ("target",)


def test_both_node_schemas_append_optional_default_one_control():
    nodes = _import_nodes_module()
    for node in (nodes.AnimaSliderTrainLoraNode, nodes.AnimaSliderTrainLoraQpolaNode):
        inputs = node.define_schema().inputs
        assert inputs[-2].name == "output_lora_prefix"
        assert inputs[-1].name == "anchor_strength"
        assert inputs[-1].kwargs["default"] == 1.0
        assert inputs[-1].kwargs["min"] == 0.0
        assert inputs[-1].kwargs["optional"] is True
    params = inspect.signature(nodes.AnimaSliderTrainLoraNode.execute).parameters
    assert list(params)[-1] == "anchor_strength"
    assert params["anchor_strength"].default == 1.0


def _node_kwargs(nodes, path):
    return {
        **{item.name: item.kwargs.get("default", object()) for item in nodes.AnimaSliderTrainLoraNode.define_schema().inputs},
        "custom_prompt_yaml_path": str(path),
        "prompt_indices": "0",
        "eval_prompt_indices": "",
        "steps": 1,
    }


@pytest.mark.parametrize("strength", [None, True, [], {}, "1", -0.1, float("nan"), float("inf")])
def test_node_rejects_invalid_strength_before_any_encoding(tmp_path, strength):
    nodes = _import_nodes_module()
    path = tmp_path / "prompt.yaml"
    path.write_text("- target: adult woman\n", encoding="utf-8")
    clip = RecordingClip()
    kwargs = _node_kwargs(nodes, path)
    kwargs.update(clip=clip, anchor_strength=strength)
    with pytest.raises(ValueError, match="anchor_strength"):
        nodes.AnimaSliderTrainLoraNode.execute(**kwargs)
    assert clip.texts == []


@pytest.mark.parametrize("strength", [None, 0.0, 0.4])
@pytest.mark.parametrize("qpola", [False, True])
def test_node_forwards_strength_to_encoding_and_training(tmp_path, monkeypatch, strength, qpola):
    nodes = _import_nodes_module()
    path = tmp_path / "prompt.yaml"
    path.write_text("- target: adult woman\n  anchor: adult man\n  anchor_weight: 0.25\n", encoding="utf-8")
    kwargs = _node_kwargs(nodes, path)
    kwargs["clip"] = RecordingClip()
    if strength is None:
        kwargs.pop("anchor_strength", None)  # A saved workflow may omit the new optional input.
    else:
        kwargs["anchor_strength"] = strength
    expected = 1.0 if strength is None else strength
    captured = {}

    def train(model, records, request, progress):
        captured.update(records=records, request=request)
        return {}, {"settings": {"anchor_strength": request.anchor_strength}}

    fake_utils = types.ModuleType("comfy.utils")
    fake_utils.ProgressBar = lambda steps: object()
    monkeypatch.setitem(sys.modules, "comfy.utils", fake_utils)
    monkeypatch.setattr(nodes.training, "train_lora_from_records", train)
    monkeypatch.setattr(nodes, "_save_lora_and_report", lambda *args: ("unused.safetensors", "unused.json"))
    if qpola:
        kwargs.update(qpola_eps=1e-8, qpola_low_vram=False)
        output = nodes.AnimaSliderTrainLoraQpolaNode.execute(**kwargs)
    else:
        output = nodes.AnimaSliderTrainLoraNode.execute(**kwargs)
    assert captured["request"].anchor_strength == expected
    assert ("anchor" in captured["records"][0].conds) is (expected > 0.0)
    assert captured["records"][0].anchor_weight == 0.25
    assert captured["request"].optimizer_type == ("qpola" if qpola else "adamw")
    assert json.loads(output[1])["settings"]["anchor_strength"] == expected
