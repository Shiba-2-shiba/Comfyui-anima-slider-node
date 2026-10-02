# Anchor preservation validation

Date: 2026-10-02. Baseline: `fe3dc33bb0f19878106bc43e96b32066019ebfa3` (`main`). Reference design: Krea2 `7350797120422918ece48af6f5c70c9ca4988e46`. This record covers CPU/software checks only; it does not establish real-model image quality.

## Environment

Linux, Python 3.12.14, PyTorch 2.14.1+cpu, pytest 9.1.1, PyYAML 6.0.3, Node.js 24.19.0. CUDA unavailable. The system Python did not contain torch; tests were run in an existing dedicated CPU environment instead. No base model weights or ComfyUI runtime were loaded.

## Commands and results

- Baseline `python -m pytest -q`: **133 passed, 2 skipped, 21 subtests passed**
- Final `python -m pytest -q`: **218 passed, 2 skipped, 608 subtests passed**
- `node --experimental-vm-modules --test tests/test_lora_name_sync.mjs`: **11 passed**
- `python -m compileall -q anima_slider_node nodes.py tests`: passed
- `python -m ruff check --select E9,F63,F7,F82 anima_slider_node nodes.py tests`: passed (targeted runtime-error lint, not a claim of full style lint)
- `git diff --check`: passed

The two unchanged skips are `test_autograd_rope1_preserves_gradient` (real comfy_kitchen eager backend unavailable) and `test_autograd_safe_comfy_kitchen_rope_patches_and_restores` (comfy_kitchen not installed). Tiny fake-backend fixtures still exercise the existing differentiable RoPE fallback, including its combination with active anchors and checkpoint recomputation.

## Added coverage

`tests/test_anchor_config.py` (47 cases): legacy positional/default compatibility; strict anchor/weight parsing; finite/nonnegative validation; anchor age-term checks; both nodes' appended optional control and forwarding; disabled encoding and RNG parity.

`tests/test_anchor_presets.py` (7 tests, including per-record subtests): frozen hashes of all 59 existing parsed YAMLs after excluding only the added fields; matched gender-only male age variants; correct opposite-gender anchors; breast anchors without size objectives; all unrelated and archived records explicitly zero. Inventory is 61 YAMLs / 483 records, 40 enabled by per-record weight and 443 disabled.

`tests/test_anchor_training.py` (31 cases): independent signed-MSE gradient reference with/without checkpointing, single/bidirectional and enhance/erase actions, nontrivial sigma weighting and teacher normalization, same latent/timestep, detached LoRA-disabled teacher, only LoRA gradients, additive loss accounting, exception-state restoration, malformed weights, zero/legacy inference/RNG parity, and no-grad evaluation. A real three-step tiny-model training run checks one optimizer step per iteration, export/base restoration, active initial/final evaluation, and nonzero preservation loss after training. Another test combines active anchors, checkpointing and autograd-safe fake comfy_kitchen RoPE.

Before implementation, the new anchor training tests failed for the missing feature; configuration and preset tests were likewise observed red. A later regression test reproduced the first-branch-only `raw_loss` report discrepancy in bidirectional mode; the fixed report now averages both branches without changing the optimizer objective. Huge integer weight validation failures were also reproduced and fixed.

## Separate baseline parity experiment

The exact baseline source was exported from the commit above. Its `flow_loss_for_record` and this branch's explicit-global-zero path were run with identical seeded tiny LoRA models and SGD updates. All loss values, LoRA gradients, final weights and global RNG states matched exactly across **12 configurations × 3 steps**: both training directions, checkpointing on/off, and teacher normalization `none` / `positive` / `neutral`, using `sigma_sqrt` weighting. This is CPU deterministic parity, not a GPU determinism claim.

## Independent review and limits

A separate reviewer inspected training, configuration, YAML preservation, node forwarding and text-adapter propagation. The report-averaging diagnostic issue was corrected with a regression test. Real Anima GPU training/outputs, actual QPOLA CUDA execution, saved-workflow loading/rendering, GPU peak memory and speed remain unverified. No preservation, zero-spillover, convergence or image-quality guarantee follows from the CPU checks.
