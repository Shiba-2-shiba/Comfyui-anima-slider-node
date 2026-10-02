# Experimental anchor preservation for Anima

This branch adds the preservation objective used by the Krea2 anchor branch to the existing Anima **denoised-output** training flow. It does not replace Anima's teacher, prompt contrast, loss weighting, or training directions with Krea2's raw-flow implementation.

## Controls and compatibility

- `anchor`: optional, single nonblank YAML string describing a subject to preserve
- `anchor_weight`: finite non-negative per-record number, default **0.0**; a positive weight requires an anchor
- `anchor_strength`: optional node-wide finite non-negative multiplier, default **1.0**, available on both AdamW and QPOLA nodes
- Effective weight is `anchor_strength * anchor_weight`. The optional node control is appended after existing inputs so saved widget ordering is preserved. Older calls can omit it

The current five selected presets have per-record weight 1.0, an experimental starting value rather than a tuned or validated setting. All other bundled records, including archived YAMLs, explicitly have weight 0.0. Custom YAMLs without these fields retain the old path. An anchor without an explicit weight remains disabled. Malformed values are rejected rather than silently coerced.

To reproduce the pre-anchor training conditions for an existing female preset, set `anchor_strength=0.0`. Zero global/per-record weight does not encode, adapt, or predict an anchor and consumes no additional random draws. The original disabled-anchor flow is intentionally retained.

## Objective and memory behavior

For the existing directions `D` (`+1` for `enhance_only`, `+1,-1` for `bidirectional`):

`L_total = L_slider + anchor_strength * anchor_weight * mean_d MSE(student_d(anchor), base(anchor))`

`L_slider` keeps its original direction average, teacher guidance and normalization, and sigma loss weighting. The separate anchor MSE is **not sigma-weighted** and is **not multiplied by eta or teacher guidance**. Adding an anchor never averages the slider loss together with the anchor or halves its coefficient.

The teacher uses the same loaded frozen base model with LoRA disabled, under `no_grad`, with detached output. Anchor teacher and each signed LoRA student use the **same detached target-trajectory latent and timestep** already selected for the slider. No second model, anchor trajectory, noise draw, or timestep sample is created.

When anchors are active, every slider and anchor forward is followed immediately by its backward while the LoRA enabled state and sign remain in scope. Checkpoint recomputation therefore sees the correct sign, and completed graphs can be released before the next student pass. All gradients accumulate into LoRA parameters before **one optimizer step**. Evaluation uses the same additive objective without backward. The active training loss returned by the internal `flow_loss_for_record` has already been backpropagated and is detached; `backward_performed` prevents another backward.

For each active record, preservation adds one base teacher forward and one student forward/backward per trained direction, plus anchor text encoding/precomputation. Peak GPU memory and runtime have not been measured on real Anima.

## Presets

- Female aging/deaging keep their existing filenames and every previous parsed prompt and numeric setting. Their anchors describe matching adult men
- New `_male.yaml` aging/deaging counterparts change only gender terms; matching adult women are preserved. Clothing, hair, pose, background and framing remain matched, including existing skirts/blouses
- Deaging retains adult-to-fully-clothed toddler intent for both genders; it is not changed into ordinary adult rejuvenation. The existing `allow_unsafe_age_terms` opt-in is still required
- Active `breast_size_slider_v4.yaml` keeps its evaluated moderate-to-larger covered-bust contrast, with matching fully clothed adult-man anchors excluding breast-size objectives. It remains `enhance_only`, with positive LoRA application
- All five presets retain `enhance_only` recommendations. No archived age/breast version is restored as a recommendation. Other sliders' anchors are future work

There are 61 bundled YAML files / 483 records: 40 eligible records and 443 explicitly disabled records. See [prompt usage](../prompts/README.md) for filenames and retained settings.

## Reports

Run reports include `anchor_strength`, per-record `anchor_weights`, `effective_anchor_records` (selected training records), teacher identity, and loss-reduction/weighting descriptions. Active steps and initial/final evaluation details include:

- `slider_loss`: original direction-averaged, sigma-weighted slider objective
- `raw_loss`: original unweighted slider MSE, averaged across directions
- `anchor_loss`: unweighted direction-averaged preservation MSE
- `weighted_anchor_loss`: effective anchor weight times anchor loss
- `total_loss`, also recorded as the existing `loss`: slider plus weighted anchor loss
- `anchor_active`, `effective_anchor_weight`, `student_directions`, teacher/backward counts, and `backward_performed`

Legacy/disabled details retain their existing loss fields. Active total losses are not directly comparable with pre-anchor slider-only losses; compare `slider_loss` separately. Active `lora_forward_backward` timing includes sequential backward, while the outer `backward` timing primarily covers diagnostics.

## Verification limits and required image evaluation

CPU tests check validation, loss arithmetic, signs, frozen-base/LoRA gradients, checkpoint/RoPE compatibility through tiny fixtures, a real multi-step optimizer loop, disabled RNG parity, and unchanged existing YAML content. See [validation record](validation/anchor-validation.md).

**Real Anima CUDA/ComfyUI training, QPOLA CUDA execution, saved-workflow rendering, peak VRAM/runtime and generated-image efficacy were not verified here.** Existing pre-anchor image evaluations do not validate the anchor-enabled presets or the new male variants. Anchors are a soft regularizer; they do not guarantee zero spillover, unchanged identity, or preserved image quality.

Before relying on preservation, compare otherwise identical real-model runs at anchor strength 0 and 1, recording model version, precision, seeds, training settings and memory. Generate target and preservation genders with held-out clothing/framing and multiple seeds, checking intended age/bust changes plus unintended face, body, clothing, pose and background changes. Inspect positive LoRA weights as the trained direction; negative weights are untrained extrapolations for these `enhance_only` presets. Keep deaging and breast-size evaluations separate and fully clothed/nonsexual. If preservation is insufficient, test the tradeoff between anchor strength and slider effect rather than assuming a guarantee.
