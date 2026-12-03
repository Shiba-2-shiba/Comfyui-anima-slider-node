# Anima Slider CK and lifecycle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Track red/green checks.

**Goal:** Run Anima slider training safely under a CK-launched ComfyUI.
**Architecture:** Scope the model attention choice and all reversible changes; check LoRA gradients, preserve checkpoint branch state, and verify existing saved workflows.
**Tech Stack:** Python >=3.10, PyTorch, ComfyUI, existing JS tests.
**Spec:** docs/specs/anima-ck-attention-training.md and docs/specs/anima-compatibility-refactor.md.

## Constraints

No new runtime packages. Preserve workflow schema, output keys, model variants, optimizer behavior and loss. Do not change external repositories.

## Tasks

- [x] Write red tests for a two-layer injection and failed checkpoint entry; add reversible mutation scopes.
- [x] Write red tests for attention selection, 28/40 coverage, mid-entry/exit failure and checkpoint replay. Add model-local attention context and use it across eval/training/backward.
- [x] Write red tests for disconnected, nonfinite, zero gradients and inconsistent optimizer groups. Validate at each backward boundary before optimizer; include first/last summaries and context restoration in reports.
- [x] Add interrupt and job exclusion tests; wire cancellation and session lifetime without changing trainer equations.
- [x] Verify source, suite, real host dispatch and bundled workflow contract. Document limitations and Paperspace 3-step check.

See docs/validation/anima-ck-training-validation.md for CPU and browser evidence, and the separate GPU acceptance steps.
