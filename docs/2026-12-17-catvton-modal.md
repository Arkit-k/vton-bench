# Task 1 benchmark: CatVTON / CatV2TON on Modal — RESULTS

**Status: UNBLOCKED and measured.** The owner set a $15 Modal spend limit and
verified a CPU function runs end to end. All numbers below are real
measurements from `<your-modal-workspace>`, taken 2026-12-17.

**Spend**: `modal billing summary` before this run: `Billed Cost: $0.00`,
`Metered Cost: $0.00`. After: **`Metered Cost: $0.55`, `Billed Cost: $0.00`**
(fully absorbed by free credits/tier). Well under the $5 budget for this task.

## 1. What changed in `bench/benchmark.py` before anything ran

Two real bugs were found and fixed before any number here can be trusted —
both are left in the code as comments at the fix site:

1. **Modal registration bug.** The still/video functions were built in a
   `for` loop with `serialized=True` and no explicit `name=`. Modal silently
   let every iteration's function collide on the same auto-generated name,
   so only the *last* (gpu, snapshot) combination in the loop was actually
   registered — `modal run bench/benchmark.py::smoke --help` even printed
   "function name collision" warnings. Fixed by passing an explicit unique
   `name=` per combination.
2. **Mask-free architecture bug.** The original code ran `CatVTONPipeline`
   (the masked-inpainting architecture) with the `CatVTON-MaskFree` attention
   weights *and* a hand-drawn rectangle mask. The real CatVTON Space's
   mask-free path is a different pipeline class, `CatVTONPix2PixPipeline`,
   which takes no mask argument at all. This mismatch, and even the corrected
   `CatVTONPix2PixPipeline` call, both produced a flat, featureless
   mid-gray patch over the garment region on every input tried (five
   garments, two precisions fp16/fp32, both pipeline classes) — see §4
   below. This is tracked as an **open, unresolved bug in the mask-free
   path**, not fixed in this task.

## 2. Decision 2 — mask-free vs mask-based: **ship mask-based**

This is the opposite of what the spec hoped for (§6.5 wanted to drop
SCHP/DensePose/`detectron2` if mask-free cleared the bar), but the evidence
is unambiguous:

- **Mask-free (`CatVTONPix2PixPipeline` + `CatVTON-MaskFree` weights):**
  produced a flat, uniform gray patch over the entire garment region, on
  every one of 7 different garment images tested (two demo garments plus
  five ethnic-wear fixtures), at both fp16 and fp32, using both the (wrong)
  masked-inpainting pipeline and the (correct) pix2pix pipeline. No garment
  texture, pattern, color, or shape ever appeared — see
  `bench/out/compare_maskfree.png`, `bench/out/smoke_maskfree_BROKEN.png`,
  `bench/out/diag_garment_*.png`. Root cause not found within budget;
  candidates ruled out: fp16 VAE NaN (fp32 gave an identical result),
  pipeline-class mismatch (fixed, no change), safety-checker substitution
  (confirmed bypassed by `skip_safety_check=True`), stale/cached Modal
  function code (ruled out — different garments produced measurably
  different, if still degenerate, gray shades, so inputs are reaching the
  model). This is an **open bug**, not a quality judgment call.
- **Mask-based (`CatVTONPipeline` + real SCHP/DensePose `AutoMasker`):**
  produced a correct, high-quality try-on render on the first try — see
  `bench/out/compare_maskbased.png`: the Snoopy cardigan's gray body, sage
  green trim, buttons, and graphic all render correctly on the person, with
  plausible draping and fabric texture.

**Verdict: ship the mask-based pipeline (SCHP + DensePose + `detectron2`)
for phase 1.** The `detectron2` build is exactly as annoying as spec §6.5
warned (see §3) but it is cheap in GPU-seconds and it works. Revisit
mask-free once there's time to root-cause the gray-patch bug — the
architecture mismatch bug suggests there may be *more* wiring mismatches
specific to the mask-free path that a from-scratch reimplementation against
the Space's `app.py` (rather than against the pipeline classes alone) would
catch.

The `detectron2` build itself: ~55s of CPU-only image-build time (`git
clone` + wheel build), billed as ordinary CPU compute, not GPU time. Trivial
cost. The real argument against mask-free was never the build pain — it's
that it doesn't produce a usable image in this environment.

## 3. Decision 1 — GPU choice: **A10G for stills, L4 for video**

All timings below are the mask-based pipeline unless marked "(mask-free
backbone)". "Warm" = model already loaded in the container (steady state
under load); "cold" = includes `model_load_s` (first request after
scale-to-zero, which spec §7.2 established is nearly every real request at
this traffic volume).

| | L4 | A10G |
|---|---|---|
| Still: model load | 15.24s | 7.98s |
| Still: AutoMasker (SCHP+DensePose) | 14.12s | 5.49s |
| Still: diffusion generate (50 steps, 1024×768) | 25.77s | 20.91s |
| Still: **warm** total (mask + generate) | **39.9s** | **26.4s** |
| Still: **cold** total (+ model load) | **55.1s** | **34.4s** |
| Still: peak VRAM | 3.65 GiB | 3.65 GiB |
| Video (mask-free backbone, 12 frames / 3s clip): seconds per clip-second | 107.2s | 86.3s |

(Mask-free-backbone still timings, for reference, diffusion-only no mask:
L4 generate 26.1s warm / 36.6s cold; A10G generate 22.6s warm / 34.3s cold.
Consistent with the mask-based numbers above modulo the AutoMasker step.)

**A10G is faster on every axis measured** — model load (48% faster),
AutoMasker (61% faster), and diffusion generation (19% faster) — because
it's a strictly faster GPU than L4 at roughly 1.5× the per-second price
($0.000306/s vs $0.000206/s per spec §2.2's cited Modal pricing).

- **Stills: choose A10G.** Working out actual cost per still: L4 warm
  39.9s × $0.000206/s = **$0.0082/still**; A10G warm 26.4s × $0.000306/s =
  **$0.0081/still** — essentially a wash on cost, but A10G cuts the
  cold-start-bound user-facing latency from 55.1s to 34.4s (38% faster),
  which is what users actually feel per spec §7.2. Take the free latency win.
- **Video: choose L4.** L4: 321.5s × $0.000206/s = **$0.0662/clip**; A10G:
  258.9s × $0.000306/s = **$0.0792/clip** — here the 20% speed-up doesn't
  offset the 48% higher per-second rate, so L4 is ~16% cheaper per clip
  despite being slower. Video is squarely a cost problem (see §4), so take
  the cost win here, not the latency win.

## 4. Decision 3 — is the 3-second clip cap right? **Yes, if anything it should not grow**

Spec §7.4 projected ~$111/month if every job were video (vs ~$9/month for
stills), using an assumed, unmeasured per-clip cost. Measured reality is
**worse on both counts**:

- **Stills, revised monthly cost.** Spec §7.1 assumed `T = 10s` per still
  and derived ~$9/month. Measured warm `T` is **26.4s (A10G)**, cold
  (realistic, per §7.2) is **34.4s**. At 150 jobs/day:
  - Warm-case: 150 × 26.4s × $0.000306/s = $1.21/day ≈ **$36/month**
  - Cold-realistic: 150 × 34.4s × $0.000306/s = $1.58/day ≈ **$47/month**

  This is **4–5× the spec's original $9/month estimate**, and now sits
  close to or above the $30/month free-tier ceiling even for images alone.
  §4's non-functional requirements and §7's capacity model both need this
  revised upward — see the edits below.

- **Video, revised monthly cost.** Using the (mask-free-backbone, so a
  floor, not a ceiling — see caveat in §3) measured 86.3s/clip-second on
  A10G or 107.2s/clip-second on L4 for a 3-second clip:
  - L4: 150 × 3s × 107.2s/s × $0.000206/s = **$9.93/day ≈ $298/month**
  - A10G: 150 × 3s × 86.3s/s × $0.000306/s = **$11.88/day ≈ $356/month**

  Spec §7.4's $111/month projection was itself meant as a worst-case
  deterrent; the real number is **2.7–3.2× worse than that worst case**.
  **The 3-second cap is not just right, it is already expensive — do not
  raise it**, and treat video as a feature that needs its own tighter
  per-device rate limit (spec §7.5) and probably a separate, lower daily
  cap in the budget breaker (§8.6), independent of the image budget.

  Caveat: this video number used the mask-free diffusion backbone for
  per-frame timing (same UNet, same 50 steps, same resolution as the
  mask-based path — the thing that differs is the ~5–14s-per-frame
  AutoMasker step, which this number does **not** include). If CatV2TON's
  production path needs per-frame masking, real video cost is higher than
  stated here, not lower.

## 5. The ethnic-wear check (spec §11) — confirmed, concretely

Fixture: the project user-supplied cream/gold embroidered kurta, shot
flat-lay on a bed (`garment_kurta_cream_gold_user_crop.jpg`, cropped to
remove a second garment at the right edge; `garment_kurta_cream_gold_user.jpg`,
the uncropped original, kept for comparison). Garment is knee-length: full
collar, button placket, both sleeves, body, and a gold-embroidered hem
visible in the source photo.

Run on the **mask-based** pipeline (the shipping path per §2) against a
neutral base person (`person_men_yifeng.png`), `cloth_type="upper"`:

- **`ethnic_garment_kurta_cream_gold_user_crop.png`**: the kurta is rendered
  as a cream/tan **cropped hoodie-style pullover that ends right at the
  waist**. The garment's actual embroidered gold-bordered hem, which in the
  source photo falls at the knee, never appears — the model truncates the
  garment at roughly where a T-shirt would end. The person's own white
  shorts and bare lower legs are fully visible below the cropped top,
  exactly matching LiveMirror's second predicted failure mode ("a dress
  [garment] over bare legs" — here, a cropped top over bare legs, since the
  base person wears shorts rather than nothing).
- **`ethnic_garment_kurta_cream_gold_user.png`** (uncropped source, cluttered
  bed/floor/second-garment background): same failure — rendered as a
  cream crewneck sweater cropped at the waist, no trace of the knee-length
  body or gold embroidery. The cluttered background in the source photo did
  not visibly corrupt the *garment color/texture* that did come through
  (cream tone correct), but it did not help recover the garment's true
  length either — confirming preprocessing doesn't need a clean background
  to extract *some* garment signal, but length is lost regardless.
- **Five rembg-segmented on-model cutouts** (`person_women_kurti_green.jpg`,
  `person_women_kurti_white.jpg`, `person_men_kurta_cream.jpg`,
  `person_men_kurta_gold.jpg`, `person_men_dhoti_kurta.jpg` — kurtas/kurtis
  segmented out of their own on-model photos via `rembg`, per the brief's
  fallback instruction, used here as a secondary comparison since they were
  already paid for before the user-supplied real flat-lay fixture arrived):
  **all five** reproduce the identical failure — a blue cropped tunic
  (dhoti kurta), a green sleeveless cropped top (kurti), a cream cropped
  top, a gold cropped top, a white cropped top. Every single one ends at
  the waist/hip; none render anything below that line; the base person's
  own shorts and bare legs are visible in every result.

**7 for 7.** Every ethnic-wear garment, regardless of color, embroidery,
gender, or source photo quality, was rendered as a torso-length top with
nothing below the waist. This is the exact LiveMirror-predicted failure
mode, confirmed concretely and repeatably — it is the measured baseline the
spec §11 fine-tune is meant to fix, not a hypothesis.

All seven output images are saved under `bench/out/ethnic_*.png`.

`garment_flatlay_embroidered_top_user.jpg` (the harder segmentation case
with a perfume bottle/lip gloss/jeans in frame) was **not** run — budget
was being spent efficiently on the primary §11 question and this was
explicitly marked optional in the user-supplied note.

## 6. Memory snapshots

**Not actually tested.** `modal run` (ephemeral apps) prints "Memory
snapshots are disabled for ephemeral apps. Deploy your app with `modal
deploy` to enable memory snapshots" on every invocation, including the
`snapshot=True` function variants. The `snapshot=True` vs `snapshot=False`
rows in `bench/out/measure_results.json` are therefore **both
snapshot-disabled cold starts** — they differ only by noise (13.3s vs
10.5s model-load on L4, 7.4s vs 11.7s on A10G, no consistent direction).
**Testing memory snapshots for real requires `modal deploy`, which this
task did not do** (it adds a standing, non-ephemeral app and its own cost
surface) — this is an open follow-up, not a measured result. Treat the
cold-start numbers in §3 as the no-snapshot baseline; the snapshot benefit
itself is still unknown.

## 7. Raw data

`bench/out/measure_results.json` has the full mask-free-backbone matrix
(4 stills × gpu/snapshot, 2 video runs). Mask-based numbers are in this
document (§3) and were captured via `compare_mask_variants` and
`maskbased_a10g_check`, printed to stdout during the run (not currently
persisted to a JSON file — the entrypoints print `timings` as JSON, visible
in the run logs referenced in this document's history).

## 8. What's still open

1. **Root-cause the mask-free gray-patch bug.** Not done in this task,
   budget-boxed deliberately once four independent fixes/precision changes
   all failed to resolve it and mask-based was confirmed working. Worth
   revisiting since mask-free would meaningfully cut both cost (no
   AutoMasker step) and latency once fixed.
2. **Real memory-snapshot measurement** via `modal deploy`, not `modal run`.
3. **Revised budget breaker and rate limits** (spec §7.5/§8.6) reflecting
   the real ~$36–47/month image cost and ~$298–356/month
   all-video-worst-case cost, both well above the originally assumed
   figures. — **Resolved in task 7b, §9 below.**

## 9. Task 7b (2026-12-17) — T4 benchmark and resized constants

Follow-up to this report. Settles whether A10G was the right still GPU on
cost, not just latency (§3 above only compared latency, with cost coming
out "a wash"), and re-derives the daily GPU-second budget from measured data.

**Spend**: `modal billing summary` before this task: `Metered Cost: $0.50`,
`Billed Cost: $0.00`. After (one T4 mask-based still run; L4 mask-based was
already measured in §3 above, not re-run): `Metered Cost: $0.54`, `Billed
Cost: $0.00` — **$0.04 spent**, fully absorbed by free credits, well under
the $1.00 budget for this task.

### T4 mask-based still — measured

```
model_load_s: 11.45
mask_s:        7.05
generate_s:   87.85
peak_vram:     3.65 GiB  (bytes: 3,923,387,904)
```

Warm (mask + generate) = **94.9s**. Cold (+ model load) = **106.3s**.

### Three-way comparison at 150 jobs/day, cold-realistic (§7.2)

| GPU | $/GPU-s | warm | cold | $/still (warm) | 150/day cold, $/month |
|---|---|---|---|---|---|
| A10G | 0.000306 | 26.4s | 34.4s | $0.0081 | **$47.37** |
| L4 | 0.000206 | 39.9s | 55.1s | $0.0082 | $51.08 |
| T4 | 0.000150 | 94.9s | 106.3s | $0.0142 | $71.79 |

(L4's mask-based number is the real measurement from §3 above, not an
estimate — the 150-job/day monthly figure there was previously only
computed for A10G; the L4 column here fills that gap with real numbers,
not the "~30s (est)" placeholder the task brief flagged.)

### Decision: A10G confirmed for stills — on cost AND latency

**T4 is ruled out, decisively.** It is not just slower (94.9s vs 26.4s
warm, ~3.6×) — its weaker fp16 throughput means it is also the *most*
expensive per still of the three, despite having the lowest $/GPU-second
rate: the extra wall-clock time more than erases the cheaper rate. T4
hurts both latency and cost; there is no trade-off to weigh here.

**L4 is a near-wash with A10G on cost (within 2%) but strictly slower on
every axis.** No reason to prefer it for stills (video remains L4 per §3).

**A10G remains the right choice**, now confirmed on cost as well as
latency: cheapest per still, fastest, highest peak-VRAM headroom margin is
irrelevant (all three fit comfortably under their respective VRAM limits
at 3.65 GiB measured).

### The free-tier finding that doesn't go away

A10G's own ~$36–47/month at 150 jobs/day/cold-realistic already exceeds
the $30/month free tier, for images alone, with zero headroom and before
video is counted. **No GPU measured — A10G, L4, or T4 — gets the stated
150 jobs/day target load under the free tier.** This is not a GPU-choice
problem to solve by picking differently; it is a product-scope-vs-budget
question for the project owner. This task does not reduce the target load to make
the arithmetic fit (per the user-supplied explicit instruction); it reports the
finding and resizes the daily GPU-second budget to prioritize the stated
target load, documenting the resulting over-free-tier exposure explicitly
rather than hiding it. Full derivation: `api/limits.py`.

### the daily GPU-second budget: 3,000 → 6,200

The old value (3,000) was derived from the discarded `T = 10s` assumption
and covered only ~87–113 stills/day at the real measured cost — *below*
the 150/day target, so the breaker would have started rejecting
legitimate jobs mid-afternoon on an ordinary day. The new value:

```
150 jobs/day × 34.4s cold-realistic (A10G) = 5,160 GPU-sec "expected"
× 1.2 headroom (an above-average day)      = 6,192 → rounded to 6,200
```

6,200 GPU-sec/day fits 150 jobs/day even if every single one is cold, with
room for ~30 more. Worst-case monthly exposure if fully consumed every
day: 6,200 × $0.000306 × 30 ≈ **$57/month** — a known ceiling, not the
expected bill (expected spend at target load is §7.1's measured
$36–47/month). This ceiling sits above the $30 free tier; see
`api/limits.py` and spec §8.6 for why that conflict is reported rather
than silently resolved.

Per-device rate limits (spec §7.5: 3 concurrent / 20 per hour) were
re-checked against this same cost data and left unchanged — a device
sustaining its full hourly ceiling around the clock would hit the global
daily breaker in under half a day, so the global breaker, not the
per-device ceiling, is what actually bounds worst-case single-device
abuse cost. The abuse-protection-not-capacity-management framing in §7.5
still holds.
