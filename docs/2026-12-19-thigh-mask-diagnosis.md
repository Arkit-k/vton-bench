# Why the thigh mask didn't move the geometry metric

Task: diagnose why `geometry_metric.py`'s `hem_position` stayed flat
(1.244 → 1.247) between stock-mask/base-weights and thigh-mask/LoRA
renders of the user-supplied kurta on `person_women_049713.jpg`, despite
`src/thigh_mask.py` being built specifically to give the model more
canvas below the hip.

**Answer: 3 — the mask reaches the model unchanged and extends well
past the hip, but the model (LoRA-finetuned or not) declines to fill
that extra canvas with garment.** This is not a mask-construction bug
and not a plumbing bug. The published mask-extension approach (LiveMirror
/ arXiv:2611.30461, spec §11) does not transfer to this garment/person
pairing as implemented — masking the extra region is necessary but not
sufficient; the frozen prior (and the attention-only LoRA trained here)
still terminates the garment at roughly the same row regardless of how
much blank canvas it's given.

## 1. Ruled out: the mask is built wrong (answer 1)

Ran a diagnostic (`src/diagnose_mask.py`, new file, not part of the
shipped pipeline) on Modal, one A10G container, parsing
`person_women_049713.jpg` once and computing both masks from the same
parser output:

```
stock (upper) mask bbox: area=128366  row_min=22  row_max=502  (image_h=1024)
thigh-covering mask bbox: area=147742  row_min=22  row_max=571  (image_h=1024)
```

The thigh mask is **69 rows / ~15% more area** than the stock mask, and
its lower edge (row 571) sits almost exactly where the fraction formula
in `thigh_mask.py` says it should: this photo's own landmarks (from
`geometry_metrics_newperson.json`) give `hip_row≈478`, `knee_row≈658`
(hip-to-knee span 180px); `478 + 0.55×180 ≈ 577`, matching the measured
571 to within parser noise. `THIGH_FRACTION=0.55` is doing exactly what
its docstring says.

Visual confirmation — mask overlaid in red on the person photo:
- `train/out/mask_stock_overlay.png` — stock mask, stops at the hip.
- `train/out/mask_long_overlay.png` — thigh mask, visibly continues
  down both thighs to roughly mid-thigh, clearly past the stock mask's
  edge.

**Answer 1 is ruled out.** The mask construction is correct and does
exactly what the docstring claims.

## 2. Ruled out: a plumbing bug drops the mask before inference (answer 2)

Cloned the actual `zhengchong/CatVTON` HF Space source locally (no GPU
needed to read Python) to check `CatVTONPipeline.__call__`
(`model/pipeline.py`) line by line:

```python
image, condition_image, mask = self.check_inputs(image, condition_image, mask, width, height)
...
mask = prepare_mask_image(mask).to(self.device, dtype=self.weight_dtype)
masked_image = image * (mask < 0.5)
mask_latent = torch.nn.functional.interpolate(mask, size=masked_latent.shape[-2:], mode="nearest")
```

The pipeline never re-derives or re-runs `AutoMasker` internally — the
`mask` argument is the only mask ever used, down to the final
`mask_latent_concat` fed to the UNet. `check_inputs` applies
`resize_and_crop` identically to `image` and `mask`, so the crop can't
desync the two.

`src/benchmark.py`'s `_infer` (lines 523-550) builds the mask
(`thigh_covering_mask(...)` when `use_long_mask=True`) and passes that
exact `mask` object straight into `pipeline(..., mask=mask, ...)` with
no intermediate reassignment. `render_owner_kurta`/`evaluate_split` both
call `_infer` with `use_long_mask=bool(lora_path)`, so "after" renders
(lora_path set) do use the thigh mask, matching the experiment's
intent.

**Answer 2 is ruled out.** The mask that was built is the mask that
reached the model, unmodified.

## 3. Confirmed: the model fills only part of the mask it was given

Overlaid the thigh mask's lower boundary (blue line, row 571, from
`mask_long_raw.png` resized to the render's 768×1024) on top of the
actual "after" render (`owner_kurta_after_newperson.png`), alongside the
geometry metric's own measured garment-bottom row (yellow line, row
520, from `geometry_metrics_newperson.json`):

`train/out/mask_vs_render_boundary.png`

The visible garment hem (yellow line) sits **51 pixels above** the
mask's actual lower edge (blue line) — the model had that space
available, unmasked, and painted bare leggings into it instead of
garment. This is the same frame the thigh mask overlay
(`mask_long_overlay.png`) shows extending to mid-thigh; the render does
not reach even halfway into that extension.

More strikingly: the "before" render (stock mask, base weights,
`owner_kurta_before_newperson.png`) has `garment_bottom_row=522`
(`geometry_metrics_newperson.json`) — **2 pixels away from the "after"
render's row 520**, despite "before"'s own mask ending 69 rows higher
(row 502) than "after"'s (row 571). The LoRA-finetuned model, given 69
extra rows of blank canvas specifically built so it could paint a
longer garment there, produced a garment hem in essentially the same
place as the un-finetuned model with a tighter mask. The extra canvas
was not used.

This is the direct, visual version of what
`docs/2026-12-19-geometry-metric.md`'s "Revision
3" already surfaced numerically (1.244 vs 1.247, no separation) — this
investigation traces *why*: not because the "after" render had no
extra room, but because the model (LoRA included) doesn't use the room
it's given.

## What this means

Masking the hip-to-knee region (the LiveMirror-style fix) is **necessary
but not sufficient** here. CatVTON's frozen base weights encode a strong
prior that upper-body garments end near the hip, and the attention-only
LoRA trained on the thigh-masked pairs did not override that prior
enough to change where the hem lands on this photo — even though the
LoRA training pairs' own targets (real photos of people in knee-length
garments) should have supplied the opposite signal. Candidate
explanations not yet tested (out of scope / budget for this
investigation):
- LoRA capacity/rank (16) or training steps may be too limited to shift
  a prior this strong — the fine-tune doc's own `<!-- FILL IN -->` gaps
  suggest the step count and pair count delivered were smaller than the
  paper's design called for (§4 of `2026-12-18-ethnic-finetune.md`).
  A weak, under-trained LoRA defaulting back to the base prior is
  consistent with everything measured here.
- The thigh mask's one-photo validation (`owner_kurta_before.png`
  showing 1.831 on `person_men_yifeng.png`) may have been bleed-through
  noise rather than a real mask-extent effect, as the geometry-metric
  doc's Revision 3 already flags — this investigation's `before`/`after`
  gap (522 vs 520 on the new person) supports that read.
- It's also possible the garment card itself (translucent/sheer tulle
  overlay, noted in the geometry-metric doc) is harder for this base
  model to extend regardless of mask, independent of the person photo.

None of these were tested here — this investigation's scope was mask
construction → plumbing → model behavior, and it stopped once answer 3
was directly confirmed. Distinguishing "LoRA undertrained" from "base
prior is categorically resistant to mask-extent alone" would need a
new LoRA run (more steps/higher rank) evaluated with this same
mask-vs-render overlay method, not just a geometry-metric number.

## Diagnostic images (all under `train/out/`)

- `mask_stock_overlay.png` — stock `AutoMasker` 'upper' mask (red) on
  `person_women_049713.jpg`.
- `mask_long_overlay.png` — `thigh_covering_mask()` output (red) on the
  same photo, visibly extended past the hip to mid-thigh.
- `mask_stock_raw.png`, `mask_long_raw.png` — the raw 0/255 mask images
  behind the two overlays above.
- `mask_vs_render_boundary.png` — the thigh mask's lower boundary (blue
  line) and the geometry metric's measured garment-bottom row (yellow
  line) drawn on the actual "after" render, showing the 51px gap.
- (Pre-existing, reused as evidence, not regenerated)
  `owner_kurta_before_newperson.png`, `owner_kurta_after_newperson.png`,
  `geometry_metrics_newperson.json`.

## Cost

`modal billing summary`:
- Before this investigation: Metered Cost **$8.28**.
- After (one diagnostic Modal run, one A10G container, one SCHP/
  DensePose parse of one photo): Metered Cost **$8.29**.
- Spend this investigation: **≈$0.01**, well under the $2 budget. (All
  other evidence — the pipeline source, the pre-existing render/metric
  files, the boundary overlay — came from a local HF Space clone and
  local image math, at zero Modal cost.)

## What was not fixed

Per instructions, nothing was fixed. `src/diagnose_mask.py` is new,
diagnostic-only tooling (reads existing masks/photos, writes images to
`train/out/`); it does not modify `src/thigh_mask.py`,
`src/benchmark.py`, or `worker/engines/catvton.py`.
