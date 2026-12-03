"""Subprocess entrypoint for native ComfyUI smoke tests (not a GPU test)."""
import asyncio
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

repo = Path(os.environ["ANIMA_TEST_NODE_ROOT"]).resolve()
sys.path[:0] = [str(Path.cwd()), str(repo)]

import comfy.options

comfy.options.enable_args_parsing()

import comfy.lora
import comfy.model_patcher
import comfy.sd
from comfy.ldm.cosmos import predict2
from comfy.ldm.modules import attention
from safetensors import safe_open
from safetensors.torch import load_file
import folder_paths
import nodes as host_nodes
from anima_slider_node import autograd_compat, gradient_validation, lora_network
from tempfile import TemporaryDirectory


def registration():
    assert asyncio.run(host_nodes.load_custom_node(str(repo)))
    adam_id = "ComfyuiAnimaSliderTrainLora"
    qpola_id = "ComfyuiAnimaSliderTrainLoraQpola"
    for node_id in (adam_id, qpola_id):
        cls = host_nodes.NODE_CLASS_MAPPINGS[node_id]
        assert cls.GET_SCHEMA().node_id == node_id
        assert tuple(cls.RETURN_TYPES) == ("LORA_MODEL", "STRING", "STRING", "STRING")
        assert {"model", "clip", "vae", "prompt_yaml", "output_lora_prefix"} <= cls.INPUT_TYPES()["required"].keys()
    graph = json.loads((repo / "workflows/anima_2_9b_slider_training.json").read_text())
    trainings = [n for n in graph["nodes"] if n["type"] in (adam_id, qpola_id)]
    assert trainings
    for node in trainings:
        cls = host_nodes.NODE_CLASS_MAPPINGS[node["type"]]
        inputs = cls.INPUT_TYPES()["required"]
        saved_names = {i["name"] for i in node["inputs"]}
        assert saved_names <= inputs.keys()
        # The seed's follow-up control (e.g. fixed/randomize) is UI-only.
        assert all(i["name"] in inputs for i in node["inputs"] if i.get("widget"))
    assert any(Path(directory).resolve() == repo / "web" for directory in host_nodes.EXTENSION_WEB_DIRS.values())


def dispatch_and_save():
    torch.manual_seed(47)
    base = torch.nn.Module()
    base.model_config = SimpleNamespace(unet_config={})
    block = torch.nn.Module()
    block.self_attn = predict2.Attention(8, n_heads=2, head_dim=4, operations=torch.nn)
    block.cross_attn = predict2.Attention(8, context_dim=8, n_heads=2, head_dim=4, operations=torch.nn)
    base.diffusion_model = torch.nn.Module()
    base.diffusion_model.blocks = torch.nn.ModuleList([block])
    base.requires_grad_(False)
    _, restore = lora_network.inject_lora_linear_modules(
        base, ["diffusion_model.blocks.*.*_attn.*_proj"], [], rank=2, alpha=2,
    )
    modules = [(n, m) for n, m in base.named_modules() if isinstance(m, lora_network.LoRALinear)]
    optimizer = torch.optim.AdamW(lora_network.lora_parameters(base), lr=1e-3)
    targets = gradient_validation.collect_lora_gradient_targets(modules, optimizer.param_groups)
    x = torch.randn(1, 4, 8)
    cond = torch.randn(1, 5, 8)
    ck = attention.attention_comfy_kitchen_int8
    reached = []

    class ReachedCK(Exception):
        pass

    def ck_container(*_args, **_kwargs):
        reached.append(True)
        raise ReachedCK

    def require_ck():
        try:
            block.self_attn(x)
        except ReachedCK:
            return
        raise AssertionError("the CK container path was not restored")

    with patch.object(predict2, "optimized_attention", ck), patch.object(ck, "container_function", ck_container):
        require_ck()
        # Exercise explicit model preference in one site and default dispatch in the other.
        block.cross_attn.comfy_attention.function = ck
        block.cross_attn.comfy_attention.method = "comfy_kitchen_int8"
        with autograd_compat.training_attention_context(base.diffusion_model, expected_block_count=1) as report:
            loss = block.cross_attn(block.self_attn(x), context=cond).square().mean()
            loss.backward()
            checked = gradient_validation.validate_lora_gradients(targets, step=1, optimizer_type="adamw", collect_details=True)
            assert checked["expected"] == checked["present"] == 16 and len(reached) == 1
            optimizer.step()
            assert all(
                getattr(attn, name).lora_up.weight.count_nonzero()
                for attn in (block.self_attn, block.cross_attn)
                for name in ("q_proj", "k_proj", "v_proj")
            )
        assert report["restored"] and block.cross_attn.comfy_attention.function is ck
        require_ck()

    state = lora_network.lora_state_dict_from_model(base)
    lora_network.restore_linear_modules(restore)
    with TemporaryDirectory() as tmp:
        class_ = host_nodes.NODE_CLASS_MAPPINGS["ComfyuiAnimaSliderTrainLora"]
        trainer_nodes = sys.modules[class_.__module__]
        with patch.object(folder_paths, "get_output_directory", return_value=tmp):
            saved, report_path = trainer_nodes._save_lora_and_report(
                state,
                {
                    "attention_training": report,
                    "lora_gradient_validation": {"policy": gradient_validation.GRADIENT_POLICY, "first_step": checked},
                },
                "loras/compat_smoke",
            )
        with safe_open(saved, framework="pt", device="cpu") as f:
            assert f.metadata()["training_attention_backend"] == "pytorch_sdpa"
            assert f.metadata()["training_attention_compat_version"] == "1"
            assert f.metadata()["gradient_validation"] == "all_selected_lora_each_step"
        assert json.loads(Path(report_path).read_text())["attention_training"]["restored"]
        loaded = load_file(saved)
        patcher = comfy.model_patcher.ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        loaded_model, clip = comfy.sd.load_lora_for_models(patcher, None, loaded, 0.5, 0)
        assert clip is None and loaded_model is not patcher
        assert len(loaded_model.patches) == 8
        assert "diffusion_model.blocks.0.self_attn.q_proj.weight" in loaded_model.patches
        assert not patcher.patches


registration()
dispatch_and_save()
print("native registration, attention and LoRA loader smoke passed")
