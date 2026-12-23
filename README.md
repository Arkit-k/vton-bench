# vton-bench

Measurement tooling and findings from running **CatVTON** and **Leffa** on
serverless GPU, from attempting the mask-extension method for long garments, and
from measuring how differently the two models treat the mask they are given.

Everything here is measured, not asserted. Where something was tried and did not
work, that is written down with the evidence, because a published method failing
to transfer is more useful to the next person than a tidy success story.

## The findings

### 1. Perceptual loss can improve 40% while the thing you care about does not move

A LoRA fine-tune aimed at making CatVTON render knee-length garments improved
LPIPS by **40%** on held-out ethnic-wear pairs (0.1978 → 0.1191, n=171, fixed
seed) and **33%** on Western pairs — with no regression.

Garment length did not change at all.

The evaluation was *self-reconstruction*: the garment card is parsed from the
target photo and the model is asked to rebuild that photo. It rewards texture
fidelity and barely tests geometry. Optimising it further would have optimised
the wrong thing.

→ `docs/2026-12-19-geometry-metric.md`

### 2. Extending the agnostic mask does not make *CatVTON* fill the extra space

The standard agnostic mask crops at the hip, which is the usual explanation for
why long garments render as hip-length tops. Extending the mask to mid-thigh
does not fix it.

Measured on one person, 1024px tall:

| | row |
|---|---|
| Stock mask lower edge | 502 |
| Thigh-covering mask lower edge | **571** (+69 rows, as designed) |
| Where the garment actually rendered | **520** |
| Stock-mask render, for comparison | 522 |

**Given 69 extra rows of canvas, the model used 2.** The mask is built
correctly and reaches the UNet unchanged — CatVTON has simply learned that upper
garments end at the hip and honours that prior regardless.

A second attempt scaled the adapter 4× (rank 64) and trained 5,200 steps on 73%
more data. The hem moved **16 pixels**: 18 of 69 rows used, gap 51px → 33px,
`hem_position` 1.244 → 1.265 on a scale where hip = 1 and knee = 2. The prior
is in the base model, and LoRA does not move it.

→ `docs/2026-12-19-thigh-mask-diagnosis.md`

### 3. ...but that is a property of CatVTON, not of mask-based try-on

The obvious reading of finding 2 is that the thigh-mask recipe does not work.
Running the same fixture through **Leffa** says otherwise — it is CatVTON that
does not work.

Same person, same kurta, same `hem_position` metric, only the mask category
changed:

| model | mask | `hem_position` | hem vs. body |
|---|---|---|---|
| CatVTON | upper-body + 69-row thigh extension | 1.244 | hip |
| CatVTON | same, after rank-64 LoRA, 5,200 steps | 1.265 | hip |
| Leffa | `upper_body` | **1.043** | hip (row 495 vs. hip 488) |
| Leffa | `dresses` | **3.134** | ankle (row 863 vs. knee 652) |
| Leffa | `upper_body`, Western cardigan control | 0.973 | hip — correctly short |

Leffa fills the mask it is given, and stops where the mask stops. Legwear and
shoes survive under `upper_body` and are repainted under `dresses`, which is
what mask obedience looks like.

So garment length is a **parameter** in one model and a **learned prior** in the
other. Changing a string moved Leffa 2.09; a 4× adapter and 5,200 steps moved
CatVTON 0.021 — **two orders of magnitude apart**, and the cheap lever is the
one that works.

The practical consequence: neither stock mask is right for a knee-length
garment. `upper_body` truncates it to a top, `dresses` inflates it into a
jumpsuit. The gap between them is where `src/thigh_mask.py` sits — which makes
it worth testing against a mask-obedient model, having been measured as useless
against a mask-ignoring one.

**Caveat, because it is one fixture:** n=1 person, n=1 kurta, plus one Western
control. This establishes that CatVTON's prior is not universal. It does not
yet establish how well Leffa holds length across garments or body types.

→ `docs/2026-12-21-model-bakeoff.md`

### 4. CatVTON keeps the pose and loses the garment; Leffa does the reverse

Finding 3 was about *length*. This one is about whether the model reproduces
the garment at all, tested on the first pair with nothing else wrong with
it: a hooded sweatshirt with a chest print and a kangaroo pocket, shot on a
hanger against a studio backdrop, onto a seated person with one arm raised
in warm indoor light. Both inputs passed a VLM pre-flight. Same A10G, same
~$0.01, both at 768×1024.

| | CatVTON | Leffa |
|---|---|---|
| hood | absent | present |
| kangaroo pocket | absent | present, seams visible |
| chest print | illegible smudge | legible |
| raglan seams | absent | visible |
| lighting | flat studio paste | matched to the scene |
| face, glasses, raised arm | preserved | preserved |
| seated lean | preserved | altered to hand-on-hip |
| background | table repainted (mask overran torso) | preserved |

CatVTON rendered *a grey top*. Leffa rendered *that hoodie*, and moved the
subject's free hand to do it. Independent benchmarking (ionio.ai, 160 pairs,
Dec 2026) describes the same split: CatVTON "flattens textures into generic
surfaces" but is "the only model you can trust to preserve a non-standard
pose."

So the two models fail on orthogonal axes, and which failure you can live
with depends on the product. For try-on the garment is the point.

The fixtures for this one are not published: the person photo is an
editorial image of a named individual and the garment shot's provenance is
unknown. The comparison reproduces with any hanger shot of a printed hoodie
and any seated, arm-raised subject.

→ `docs/2026-12-23-leffa-hoodie.md`

### 5. Measured CatVTON costs on serverless GPU

| | |
|---|---|
| Still, mask-based, A10G | 26.4s warm / 34.4s cold at 50 steps |
| Same at 20 steps | 20.73s — **1.6× faster, quality held** |
| Peak VRAM | 3.84 GB |
| T4 | 3.6× slower — and therefore *more* expensive per image despite a lower hourly rate |
| Mask-free variant | produced a flat grey slab on 7/7 garments; unresolved |

→ `docs/2026-12-17-catvton-modal.md`, `docs/2026-12-18-catvton-optimisation.md`

### 6. Public ethnic-wear datasets are thumbnails

Sampling 400 images each from two widely-cited public ethnic-wear datasets
gives a **median short side of 173–180px**, against a 768×1024 render target.
A 256px minimum-resolution filter rejects **60–82%** of them before any other
check runs. If you are planning to fine-tune on these, that is the ceiling you
will hit, and it is a property of the data rather than of your filter.

## The tooling

| File | What it does |
|---|---|
| `src/geometry_metric.py` | `hem_position` — how far down the body a rendered garment reaches, normalised to shoulder/hip/knee landmarks. 0 = shoulder, 1 = hip, 2 = knee. Catches what LPIPS misses. |
| `src/thigh_mask.py` | Thigh-covering variant of CatVTON's agnostic mask |
| `src/diagnose_mask.py` | Overlays the supplied mask's lower boundary on the render, so "the model ignored the mask" becomes a number in pixels |
| `src/benchmark.py` | CatVTON/CatV2TON on Modal — GPU and step-count matrices, mask variants |
| `src/bakeoff.py` | Runs Leffa (and an unfinished IDM-VTON path) on the same fixtures and metric as CatVTON, so the numbers are comparable. `leffa_control` is the mask-obedience test behind finding 3. |

### Known limitation of `hem_position`

Human parsers merge garment and legwear when they **share a tone**, so the
measured hem lands on the legwear's hem instead of the garment's. On a cream
kurta over cream trousers this inflates the score by roughly 0.5–0.8.

This matters because monochrome outfits are common in exactly the clothing this
was built to measure. Evaluation renders therefore use a base person in dark
legwear, which sidesteps it by construction. **It is not fixed for arbitrary
user photos.** Three attempted fixes — colour-derivative boundary search, a
block change-point detector, and a leg-silhouette split — each corrected the
same-tone cases while breaking a case that already worked, and were rejected
rather than shipped.

## Running it

The model work runs on [Modal](https://modal.com); the parser needs a GPU.

```bash
modal run src/benchmark.py::smoke
modal run src/diagnose_mask.py::diagnose
```

Weights come from `zhengchong/CatVTON` on HuggingFace. Note that the original
GitHub repositories for CatVTON and CatV2TON **404 as of November 2026** — if
you depend on these models, mirror the weights somewhere you control.

## Fixtures

`fixtures/` holds the demo images used in the measurements above, with
provenance in `fixtures/ATTRIBUTION.md`.

The kurta that findings 2 and 3 are measured on is **not** among them: it is a
photo of a privately owned garment. `src/bakeoff.py` says so and exits with
instructions rather than failing obscurely. Substitute any knee-length kurta
flat-lay — but use the same one for every model you compare, or the baseline
moves underneath the number.

## Licence

MIT.
