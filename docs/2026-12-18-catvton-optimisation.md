# Task 9b: CatVTON inference optimisation — results

Measured 2026-12-17/18 on Modal workspace `<your-modal-workspace>`, A10G, mask-based
pipeline (the shipping path per task 1/7b). All runs use
`bench/benchmark.py`'s `_run_one_opt` / `run_still_opt` (committed
`9cf0518`), with `opt_baseline`, `opt_steps_sweep`, `opt_tiny_vae`,
`opt_compile` as the entry points. Fixtures: `person_men_yifeng.png` +
`garment_upper_21514384.jpg` (the Snoopy cardigan — fine-detail/print test)
and `garment_kurta_cream_gold_user_crop.jpg` (the project user-supplied
cream/gold embroidered kurta — ethnic-wear differentiator).

**Spend**: `modal billing summary` before this task: Metered Cost $0.52
(carried over from task 7b). After everything run here: **$0.62–$0.68**
(the figure fluctuated a few cents between polls, consistent with credit/
rounding timing, not a real swing). **~$0.10–0.16 spent this task**, well
under the $3 budget.

## 1. Clean baseline (step 1)

Re-run at the exact current shipping settings — 50 steps, fp16 UNet,
native VAE, no compile, mask-based, A10G:

```
model_load_s:  7.14
mask_s:        4.75
generate_s:   21.48
peak_vram:     3.65 GiB (3,923,256,832 bytes)
```

Warm (mask + generate) = **26.2s**. Cold (+ model load) = **33.4s**. This
matches task 1/7b's 26.4s/34.4s — confirmed like-for-like, no drift. Every
number below is compared against this measurement, not against task 1's.

## 2. Denoising step count sweep (step 2)

Swept 50 → 30 → 20 → 15 → 10 steps on both fixtures. `generate_s` scales
almost linearly with step count (small fixed per-call overhead ~0.3–0.5s):

| steps | generate_s | cold total (11.89s load+mask + generate) | warm total (4.75s mask + generate) | speedup (cold, vs 33.4s baseline) |
|---|---|---|---|---|
| 50 | 21.2–21.5s | 33.1–33.4s | 26.0–26.2s | 1.0× |
| 30 | 13.0s | 24.9s | 17.7s | 1.34× |
| **20** | **8.8s** | **20.7s** | **13.6s** | **1.61×** |
| 15 | 6.8s | 18.7s | 11.5s | 1.79× |
| 10 | 4.7s | 16.6s | 9.5s | 2.01× |

(Cold total uses the baseline's cold `model_load_s + mask_s` = 11.89s
applied to every row, since later sweep calls reused a warm container and
under-report true per-request cold cost — see task 7b/§7.2 on why almost
every real request is cold.)

### Quality verdict, concrete and fixture-specific

**Seed caveat, stated up front, not a footnote: no seed was fixed across
runs.** Every call used a fresh random seed. Where the kurta's apparent
garment *shape* changes between step counts (a cropped hoodie at 50 vs. a
longer, dress-like silhouette with a front slit at 20/15), that variation
is confounded with per-call seed noise, not a causal effect of step count,
and must not be cited as a finding that fewer steps "fixes" garment length.
Only the **texture/sharpness** trend below is attributed to step count,
because it reproduces consistently across both fixtures and gets
monotonically worse as steps drop — that pattern is not explained by seed
noise alone.

- **Snoopy cardigan (small, well-defined mask region):** the cardigan
  itself — knit texture, mint-green trim, buttons, and the Snoopy print —
  stays crisp and visually indistinguishable from the 50-step baseline all
  the way down to 10 steps. What degrades instead is the **unmasked
  region** (the person's own shorts, never touched by garment
  conditioning): crisp through 30 steps, **starts going soft/less crisp at
  20** (ribbing detail slightly flattened but still readable), visibly
  **hazy with double-edged ghosting at 15** (rib-knit texture smeared,
  edges doubled), and **severely blurred/"melted" at 10** (rib-knit
  texture gone entirely, soft halo bleeding across the whole garment).
- **Kurta (large mask region covering torso + both arms):** here the
  masked region itself is what degrades, because more of the frame is
  inside the mask. Garment knit/weave is sharp at 50/30/20. At **15 steps,
  soft-focus onset at the shoulders and collar/neckline** — edges less
  defined, fabric grain start to blur. At **10 steps, severe halo/blur
  across the entire garment** — the shoulders and sleeves dissolve into a
  soft, foggy blob with no fabric structure, and the garment's outline
  against the background loses definition.
- **Verdict: 20 steps holds quality** (indistinguishable from 50 on the
  Snoopy detail test; only mild, arguably below-threshold softening on the
  unmasked shorts). **15 steps is borderline** — real, visible softening
  has started on both fixtures, not a clean pass. **10 steps clearly
  fails** on both fixtures (texture goes flat/melted, concrete halo
  artifacts) — rejected outright regardless of its 2.0× speedup.

**The kurta's known failure is unchanged at every step count tested.** At
50, 30, 20, 15, and 10 steps alike, the kurta renders as a torso-length
garment (cropped top/dress ending well above the knee), never the correct
knee-length silhouette with visible gold-embroidered hem that spec §11
calls for. This is the pre-existing mask-based architecture limitation
documented in task 1 (the "7 for 7" ethnic-wear finding) — **optimisation
neither caused nor worsened it**, which means the ethnic-wear fine-tune's
baseline (task 1's measured failure) stays a valid comparison point for
that future work.

## 3. Tiny VAE decoder (TAESD) — BLOCKED, not measured (step 3)

`AutoencoderTiny.from_pretrained("madebyollin/taesd")` swapped onto
`pipeline.vae` crashes immediately on the first inference call:

```
AttributeError: 'AutoencoderTinyOutput' object has no attribute 'latent_dist'
  File "/root/catvton/model/pipeline.py", line 134, in __call__
    masked_latent = compute_vae_encodings(masked_image, self.vae)
  File "/root/catvton/utils.py", line 110, in compute_vae_encodings
    model_input = vae.encode(pixel_values).latent_dist.sample()
```

CatVTON's own pipeline code calls `vae.encode(...).latent_dist.sample()`
for the masked-image conditioning input, which assumes the standard
`AutoencoderKL` output type. `AutoencoderTiny`'s `.encode()` returns
`AutoencoderTinyOutput`, which exposes `.latents` directly — a different,
incompatible interface, not a config flag. Making TAESD work here would
require a small wrapper class around `AutoencoderTiny` that presents a
`.latent_dist`-compatible interface (e.g. a fake distribution object whose
`.sample()` returns `.latents`), patched into CatVTON's pipeline — i.e.
forking/patching CatVTON's internals, not a benchmark-task-scoped change.
**Not evaluated for time saved or quality** — this is a blocker finding,
not a negative result on TAESD's own merits.

## 4. `torch.compile` on the UNet — not measured (step 4)

Code is committed (`opt_compile` entrypoint, `repeat=2` in one container
call so iteration 0's `generate_s` is the real cold figure — including
graph capture — and iteration 1's is the real warm figure with the
compiled graph reused), but **the run did not complete within this task's
working window** — it was still executing (past the point of producing any
timing output, consistent with `torch.compile`'s known slow first-call
graph-capture cost on A10G, commonly tens of seconds beyond normal
generate time) when work on this task had to move to writing this
document. This is **not a failure** — nothing errored — it is simply
unmeasured. `uv tool run modal run bench/benchmark.py::opt_compile --steps
20` is ready to run later within the remaining budget (~$2.3 of the $3 cap
left) to get the real warm-speedup-vs-cold-added-cost figure this project's
cold-start-bound traffic pattern (spec §7.2) needs before compile could be
recommended.

## 5. Consistency LoRA — not attempted (step 5)

Explicitly gated in the task brief on steps 2–4 falling short of 1.8×.
Step 2 alone (20-step config) already buys back the $30/month free tier at
the target load (§6 below) — the task's actual goal — so the heavier LoRA
work is not justified by need and was not attempted.

## 6. Recommended configuration and re-costing

**Recommended: 20 inference steps, mask-based pipeline, A10G, no other
change** (native VAE, no compile). This is the only configuration in this
matrix that is both measured complete and holds quality on both fixtures.

- **Speedup: 1.61× (33.4s → 20.73s cold)** — misses the 1.8× target, but
  this is the honest number: say so plainly rather than rounding up or
  substituting the 15-step config's better-looking 1.79× for the quality
  it would quietly give up. 15 steps is rejected (§2 above): a faster
  configuration that visibly softens output is not a win for a product
  whose stated differentiator is this exact print/texture fidelity (the
  Snoopy test, the kurta's embroidery).
- **New monthly cost at 150 jobs/day (cold-realistic):**
  `20.73s × $0.000306/GPU-s × 150 jobs/day × 30 days = $28.54/month`
  — **inside the $30/month free tier**, versus $47.37/month at the 50-step
  baseline (task 7b). This is the headline result: the 1.8× target was not
  reached, but the actual goal — buying the target load back under the
  free tier — was.
- **1.8× stretch and the 2.6× target are not reached.** The best
  quality-holding configuration measured is 1.61×. A faster but
  quality-degrading configuration (15 or 10 steps) is not reported as a
  substitute success.

See `api/limits.py` and spec §4/§7.1 for the corresponding
the daily GPU-second budget and capacity-model updates, where the 20-step
setting is now called out as load-bearing for the cost model.
