"""Opt-in CPU smoke against a real ComfyUI checkout with its dependencies.

The real Predict2/AttentionTensorContainer/wrapper run on CPU. The CUDA CK
container entry is replaced by an observable sentinel, not run as a GPU test.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_native_comfy_dispatch_registration_and_lora_loader():
    checkout = os.environ.get("ANIMA_COMFYUI_TEST_ROOT")
    if not checkout:
        pytest.skip("set ANIMA_COMFYUI_TEST_ROOT to a ComfyUI checkout with dependencies")
    root = Path(__file__).resolve().parents[1]
    harness = root / "tests" / "comfy_integration_smoke.py"
    result = subprocess.run(
        [sys.executable, str(harness), "--cpu"],
        cwd=Path(checkout).resolve(),
        env={**os.environ, "ANIMA_TEST_NODE_ROOT": str(root)},
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "native registration, attention and LoRA loader smoke passed" in result.stdout
