# Geometry metric for rendered try-on images

Built because the ethnic LoRA fine-tune improved LPIPS 40%/33%
(ethnic/Western, `docs/2026-12-18-ethnic-finetune.md`)
while visibly making the user-supplied kurta try-on *worse*: the base model
rendered the knee-length kurta correctly (sleeves, correct hem); the
fine-tuned model rendered richer fabric texture but the wrong geometry —
garment ending at the hip, distorted shoulders, a floating sleeve
artifact. LPIPS, being self-reconstruction against the same photo the
garment card was parsed from, never saw this: it rewards texture
fidelity and does not test garment geometry. `src/geometry_metric.py`
scores garment geometry directly from a rendered image, so this
disagreement becomes a number instead of something only noticed by eye.

Code: `src/geometry_metric.py`. Reuses `AutoMasker.preprocess_image`'s
`densepose`/`schp_lip`/`schp_atr` outputs exactly as `src/thigh_mask.py`
and `train/pairs.py` already do — this module does not re-parse images,
it scores the parser outputs that already exist for that purpose.

## Revision note (this version)

The first version of this doc concluded that 5 of the 7
`ethnic_garment_*` renders "are not visually crop tops" and treated that
as a mismatch with the task brief. **That conclusion was wrong — it was
itself a symptom of the bug this doc goes on to describe.** The
coordinator inspected `men_kurta_cream`, `men_kurta_gold` and
`women_kurti_white` directly and confirmed all three garments clearly
end at hip level in the render, well above the shorts hem. The fixtures
are fine; my earlier reading of the metric's numbers as if they were
ground truth was not. This revision keeps the original wrong conclusion
below (crossed out in spirit, not deleted) and replaces it with the
corrected analysis, three attempted fixes, and why none of them shipped.

## Method

**Landmarks** (from DensePose's own region groups — `torso`, `thighs`,
`legs` — read out of `model/cloth_masker.py`'s `DENSE_INDEX_MAP`, not
re-derived):
- `shoulder_row` = top of the torso region.
- `hip_row` = average of torso-bottom and thigh-top (they should nearly
  coincide at the pelvis; falls back to whichever is present if the
  other region wasn't detected).
- `knee_row` = average of thigh-bottom and leg-top, same fallback logic.

**Garment region**: the same label union `train/pairs.py` already uses
to build training pairs — `GARMENT_LABELS_LIP = ["Upper-clothes",
"Dress", "Coat", "Jumpsuits"]` (SCHP-LIP) unioned with
`GARMENT_LABELS_ATR = ["Upper-clothes", "Dress"]` (SCHP-ATR) — read
directly off the *rendered* image being scored, not off the input
garment card.

**Metrics reported** (normalized by the image's own body landmarks or
body-scale unit, never raw pixels):

| metric | definition | what it targets |
|---|---|---|
| `hem_position` | piecewise-linear, 0 = garment ends at shoulder, 1 = ends exactly at hip, 2 = ends exactly at knee | garment length (the headline failure) |
| `coverage_ratio` | garment pixel area ÷ (shoulder-to-hip pixel distance)² | garment area, scale-invariant |

**Symmetry and connected-component fragmentation were removed in this
revision.** They were in the first version, meant to catch the "after"
render's floating one-sided sleeve. Tested directly against that case:
symmetry barely moved (0.986 → 0.953) and fragmentation reported 1
component / ~100% largest-fraction on *both* the correct and the wrong
render — the floating sleeve stays pixel-adjacent to the main torso
blob in the 2D silhouette (it only reads as "floating" in a 3D/visual
sense), so plain 2D connected-components never saw it. Per the
coordinator's instruction — validate or remove, don't ship an
unvalidated number — both are now removed rather than kept as
decoration.

## What it cannot measure

Colour accuracy, print/embroidery fidelity, fabric realism/drape,
whether the *correct* garment was rendered at all (a geometrically
perfect render of the wrong garment scores well here), anything about
face/identity preservation, left/right symmetry or fragmentation
(removed, see above) — **and, as of this revision, garment extent on a
render where the garment and the legwear beneath it share a tone.** That
last one is not a small-print caveat; it is the central finding below.

## Run (Modal)

```
modal run src/geometry_metric.py::measure --out-json train/out/geometry_metrics.json
```

One A10G container, one SCHP/DensePose load. This revision's run scored
the 9 validation images plus 5 of the original Wikimedia on-model source
photos the ethnic renders were generated from (14 images total, still
one container). `modal billing summary` stayed at Metered Cost **$8.22**
before and after (rounds to the same cent at this scale) across the
dump-for-local-iteration run, the final verification run, and the
original run reported in the first version of this doc — total spend
across all of this work is **≈$0.02–0.03**, far under the $1 budget.

## Result 1: does it still separate the project owner-kurta before/after case?

**Yes, unchanged** (the formula wasn't touched; only the unvalidated
extra metrics were removed):

| image | hem_position | coverage_ratio |
|---|---|---|
| `owner_kurta_before.png` (correct, knee-length) | **1.831** | 0.978 |
| `owner_kurta_after.png` (wrong, hip-length) | **1.287** | 0.686 |

Verified again (unchanged from the first version) by drawing the
computed shoulder/hip/knee/garment-bottom rows back onto both images:
the `garment_bottom` line lands almost exactly on the visible hem in
both renders. This is the one case in this whole investigation where
the raw SCHP-based measurement is directly, visually confirmed correct.

## Result 2: the 7 `ethnic_garment_*` renders — corrected

```
image                                          hem_pos  coverage
ethnic_garment_kurta_cream_gold_user.png         0.940    0.5539
ethnic_garment_kurta_cream_gold_user_crop.png    1.344    0.5925
ethnic_garment_kurta_men_dhoti_kurta.png         0.894    0.6269
ethnic_garment_kurta_men_kurta_cream.png         1.725    0.6406
ethnic_garment_kurta_men_kurta_gold.png          1.707    0.5929
ethnic_garment_kurta_women_kurti_green.png       1.223    0.5354
ethnic_garment_kurta_women_kurti_white.png       1.802    0.7144
```

(Numbers unchanged from the first version — the underlying computation
didn't change, only the interpretation below did.)

**Corrected finding: all 7 of these renders are plausible candidates for
the "truncated to a crop top" failure the task brief describes; the
metric's numbers for 3 of them (`men_kurta_cream`=1.725,
`men_kurta_gold`=1.707, `women_kurti_white`=1.802) are wrong, reading
"near-knee" for garments the coordinator confirmed visually end at the
hip.** The root cause identified in the first version of this doc was
correct even though the conclusion drawn from it was not: where the
rendered garment and the shorts beneath it are close in colour/texture
(cream-on-cream, white-on-white — a common ethnic-wear palette), SCHP's
`Upper-clothes`/`Dress` labelling merges the two into one region, and
`garment_bottom_row` lands on the **shorts' leg-opening hem**, not the
true garment hem. Confirmed directly by drawing the computed rows back
onto 2x-upscaled crops of each image: for `men_kurta_gold.png`, the
`garment_bottom` line sits exactly on the ribbed shorts' leg opening,
several hundred pixels below where the sweater/kurta fabric visibly
ends.

### Independent cross-check: the garment's own source photo

Each of the 5 non-owner `ethnic_garment_*` renders was generated
(`bench/benchmark.py::ethnic_check`) from a named Wikimedia on-model
photo (`bench/fixtures/ATTRIBUTION.md`: "All are full-body, knee-length
kurta/kurti on a person"). Those source photos are full-body, so the
*same* landmark pipeline can be run on them directly — an entirely
different image, parsed independently of the render — giving a
`source_hem_position`:

| render | render hem_position | source_hem_position | gap (source − render) |
|---|---|---|---|
| `men_dhoti_kurta` | 0.894 | 2.232 | 1.338 |
| `men_kurta_cream` | 1.725 | 2.010 | 0.285 |
| `men_kurta_gold` | 1.707 | 1.917 | 0.210 |
| `women_kurti_green` | 1.223 | 2.320 | 1.097 |
| `women_kurti_white` | 1.802 | 2.104 | 0.302 |

All 5 source garments measure as genuinely knee-length or longer
(`source_hem_position` 1.9–2.3), confirming the attribution file's own
claim. The **size of the gap is itself diagnostic**: `men_dhoti_kurta`
and `women_kurti_green` (high-contrast garment-vs-legwear colours, clean
SCHP segmentation) show large gaps (1.1–1.3) — a real, large,
plausible truncation. The 3 flagged same-tone cases show *much smaller*
gaps (0.21–0.30) despite the coordinator confirming visually similar
truncation severity. A small gap here is not reassuring; it is the
signature of the render-side measurement being inflated by the same-tone
merge, which partially cancels out a real, large truncation. **This
comparison does not fix the render-side number — it independently
corroborates that it's wrong, and shows that a small source/render gap
must not be read as "this one's fine."**

`cream_gold_user`/`cream_gold_user_crop` have no entry: their source is
the user-supplied flat-lay photo of the garment alone (`bench/benchmark.py`'s
docstring: "shot flat-lay on a bed"), with no person and therefore no
body landmarks to measure — not a gap we could fill, a genuine absence
of ground truth in that specific input.

## Three attempted fixes, all rejected after testing

The coordinator proposed two approaches: (1) find the true boundary
inside the SCHP-merged region via colour/texture discontinuity, and (2)
anchor against the input garment's own proportions. Both were tried,
plus a third (geometric, not colour-based) idea. All three were tested
against the one case that must not break
(`owner_kurta_before.png`/`owner_kurta_after.png`) and the three
same-tone cases that must improve. None shipped.

**1. Per-row colour-derivative boundary search.** For each row within
the torso's column span, computed the mean foreground colour (restricted
to DensePose-foreground pixels, to exclude backdrop), smoothed over a
small window, and looked for the row of maximum frame-to-frame colour
change within `[hip_row, schp_bottom_row]`. Result: it *did* pull the 3
same-tone cases down toward hip-length (`men_kurta_cream` 1.725→1.148,
`men_kurta_gold` 1.707→1.129, `women_kurti_white` 1.802→1.076 at one
tested configuration) — but it also pulled `owner_kurta_before.png` down
from 1.831 to 1.093, because that garment has a sheer/translucent tulle
overlay with a genuine, gradual tonal gradient that the detector
mistook for a hem. Rejected: fixing the 3 target cases while breaking
the one validated case is not a net improvement, it's trading one wrong
answer for another.

**2. Two-window block-step change-point detector.** Same idea with more
smoothing: compare a block of rows above a candidate split to a block
below it (averaging out short-range texture/embroidery noise that
tripped up attempt 1), take the split with the largest colour-mean
difference. Rejected for the same reason: on `owner_kurta_before.png`
the sheer fabric's gradient still produces a smooth, wide "step" that
this method cannot distinguish from a real hem (plateaus around row
545, well short of the true hem at row 647), and it still refined
`owner_kurta_before.png` down to 1.238 while only partially correcting
the target cases (e.g. `men_kurta_gold` stayed at 1.707 — in that
image's case the colour signal in the merged region turned out to be
monotonic with no clear local peak at all, i.e. the render may contain
*no* recoverable colour boundary between the garment and the shorts).

**3. Leg-silhouette-split detector (geometry, not colour).** Hypothesis:
a kurta drapes as one contiguous silhouette across both legs; shorts/bare
legs show as two separate columns once the garment ends. Looked for the
first row below the hip where the DensePose-foreground silhouette splits
into two disjoint horizontal segments. Rejected after testing: it found
a "split" at essentially the same row (544–565) in *every* image
regardless of actual garment length — including `owner_kurta_before.png`,
whose garment is known to extend to row 647. This means DensePose's
per-row foreground estimate reflects its own anatomical pose prior (an
estimate of where the legs separate), not what is actually drawn over
them, so this signal doesn't track the rendered garment at all.

**Conclusion**: a reliable, un-tuned fix to the same-tone merge problem
is not achievable with simple per-image pixel/geometry heuristics within
this investigation's effort. The raw SCHP-based `hem_position` is kept
as the only reported number, with the failure mode documented in the
module docstring, this doc, and the per-image caveat below, rather than
shipping any of the three variants as a false "fix".

## Which numbers to trust

- **Trust `hem_position`/`coverage_ratio`**: `owner_kurta_before.png`,
  `owner_kurta_after.png`, `ethnic_garment_kurta_men_dhoti_kurta.png`,
  `ethnic_garment_kurta_women_kurti_green.png` — confirmed by visual
  inspection and/or the large, plausible source/render gap.
- **Do not trust `hem_position`/`coverage_ratio` as reported** on
  `ethnic_garment_kurta_men_kurta_cream.png`,
  `ethnic_garment_kurta_men_kurta_gold.png`,
  `ethnic_garment_kurta_women_kurti_white.png` — confirmed by direct
  visual inspection (coordinator) to be hip-length, scored "near-knee"
  (1.7–1.8) by this metric. All three are known same-tone
  garment-over-legwear renders.
- `ethnic_garment_kurta_cream_gold_user.png` /
  `..._crop.png` — scored below hip (0.94 / 1.34) with no source photo
  to cross-check against (flat-lay input, no body). Not independently
  confirmed either way in this investigation.
- Symmetry and fragmentation — removed; see above.

## Revision 3: fix the base person instead of the measurement

The real fix turned out not to need (a) or (b) below at all. The merge
only happens because the rendered garment and the rendered *legwear*
share a tone — and the legwear is not a property of the garment, it's a
property of the **base person fixture**, which this project chooses.
`person_men_yifeng.png` (the base used for every render measured so far)
wears **cream shorts** — exactly what collides with cream/white/gold
kurtas. Swapping to `bench/fixtures/person_women_049713.jpg` (purple
tee, **black leggings**, clean grey studio background) makes the
garment/legwear boundary unmissable for any light-coloured garment, at
zero measurement-side cost.

**Re-rendered** the project owner-kurta before/after pair and all 5 ethnic cases
with a known source photo onto the new base person (same garment cards,
same LoRA checkpoint, same seed/steps — only the base person changed),
using `src/benchmark.py`'s existing `_infer`/`_load_pipeline`/
`_load_masker` (a temporary, uncommitted script; not part of the shipped
module). Then re-ran `src/geometry_metric.py::measure` on the new
renders.

### Ethnic cases: the fix worked, cleanly

```
image (on person_women_049713)      hem_position  coverage_ratio  source_hem_position  gap
men_dhoti_kurta                           0.969          0.626              2.232       1.263
men_kurta_cream                           1.011          0.642              2.010       0.999
men_kurta_gold                            0.990          0.617              1.917       0.927
women_kurti_green                         1.249          0.559              2.320       1.071
women_kurti_white                         1.229          0.522              2.104       0.875
```

(`source_hem_position` is unchanged from the earlier cross-check — the
source photos didn't change, only the base person the garment was
rendered onto did.)

All 5 now read **hip-length** (0.97–1.25, tightly clustered), including
the 3 that previously misread as "near-knee" (1.7–1.8) on the old,
same-tone base person. The source/render gap, which was suspiciously
*small* (0.21–0.30) on exactly those 3 cases before, is now **large and
consistent across all 5** (0.875–1.263) — the predicted validation
signature. This is a clean confirmation that the earlier numbers were a
measurement artifact of the old base person's shorts, not a real
property of these renders: all 5 garments are genuinely knee-length at
the source and genuinely truncated to hip-length in every render tested
so far, regardless of which base person they're rendered onto.

### Owner-kurta before/after: the separation did NOT survive

```
image (on person_women_049713)      hem_position  coverage_ratio
owner_kurta_before_newperson.png          1.244          0.592
owner_kurta_after_newperson.png           1.247          0.540
```

On `person_men_yifeng.png` these were 1.831 vs 1.287 — a clear, large
gap. On `person_women_049713.jpg` they are 1.244 vs 1.247 — statistically
indistinguishable. **The before/after separation this metric's
Requirement 1 was validated against does not reproduce on a different
base person.** Reporting this as the finding, not re-rendering a third
time to look for a person that reproduces it.

Looked into why rather than leaving it unexplained: both the "before"
owner-kurta render here and all 5 "after"-less ethnic renders above use
the *stock* `AutoMasker` "upper" mask (`lora_path=None` →
`use_long_mask=False` in `_infer`) — and `src/thigh_mask.py`'s own
docstring documents that this stock mask's `MASK_DENSE_PARTS['upper']`
"stop[s] at the hip" by construction, which is the reason the project
built the thigh-covering mask in the first place. Every stock-mask
render measured on the new person (`owner_kurta_before_newperson`, all 5
ethnic cases) lands in the same tight 0.97–1.25 hip-length band. The
original `owner_kurta_before.png` (on `person_men_yifeng`, 1.831) is the
outlier here, not the rule — it's the one case where diffusion happened
to bleed past the stock mask's hard boundary rather than a reliable,
repeatable property of the base model. The "after" render (LoRA +
thigh-covering mask, which should have *more* canvas) still landed at
1.247 on the new person, barely different from "before" — the extra
mask canvas didn't translate into extra achieved length for this
garment/person pairing, which calls into question how reliably the LoRA
fine-tune actually extends garments versus how much the one originally
observed success was specific to that one photo. This needs more than
one person/garment pair to answer properly; it is flagged here, not
answered.

### What this does and does not buy

**Does**: makes `hem_position`/`coverage_ratio` trustworthy *for
evaluating the ethnic-wear fine-tune* on renders generated with a
deliberately-chosen, contrasting-legwear base person — which is fully
within this project's control, since the project renders its own
evaluation set. The ethnic-case validation above is now solid.

**Does NOT**: fix the metric in general. **A real user photographing
themselves in a monochrome kurta-and-matching-pyjama (a normal, common
case, not an edge case) would still defeat this measurement exactly as
before** — the fix is "pick a base person with contrasting legwear",
which only works when the base person is something *we* chose for
evaluation. A user's own photo is whatever they're wearing, and this
metric would silently mis-score it the same way it mis-scored
`men_kurta_cream`/`men_kurta_gold`/`women_kurti_white` before this
revision. Anyone pointing this metric at user-submitted photos needs to
know that going in — it is not a general-purpose geometry metric, it is
an evaluation-harness metric that depends on a choice this project makes
about its own test fixtures.

## Recommendation for whoever picks this up next

For evaluating future fine-tunes: keep using a high-legwear-contrast
base person (`person_women_049713.jpg`, or the pink-legging alternates
`person_women_kurti_green.jpg`/`person_women_kurti_white.jpg`) for any
render this metric will score — it costs nothing and removes the
dominant failure mode.

For the project owner-kurta before/after comparison specifically: the separation
observed on `person_men_yifeng.png` does not generalize to
`person_women_049713.jpg`. Before trusting "the fine-tune makes geometry
worse" as a general claim, re-run the before/after comparison across
several base person/garment pairs, not one.

For the metric in general (user photos, not evaluation renders): a real
fix for the underlying same-tone segmentation merge still needs either
(a) a better/retrained garment-vs-legwear segmentation model — an SCHP
limitation, not something fixable by scoring its output differently —
or (b) a human-verified calibration set large enough to train a small
boundary classifier, not a hand-rolled heuristic threshold. Post-hoc
pixel statistics were tried three different ways in revision 2 and none
were robust enough to trust. Until one of those exists, treat
`hem_position`/`coverage_ratio` as reliable only when the garment and
legwear visibly contrast in colour (by the project's own choice of base
person, or by eye on a same-tone user photo) — it is not safe to trust
on a same-tone render regardless of who took the photo.
