# Leffa vs CatVTON on a garment with structure

**Status: DECIDED.** Leffa replaced CatVTON as the production engine on
2026-12-23. CatVTON remains selectable.

## The test

The first comparison with no confounds. Every earlier judgement of CatVTON
had one stacked on it — a sideways EXIF-7 capture, a two-model lifestyle
garment photo, a dark close-crop selfie — and each got fixed in turn, which
looked like excuse-making even when the fixes were real. This pair has none
of them:

- Person: `fixtures/person_cafe_seated.jpg` — seated in a cafe, one
  arm raised behind the head, warm indoor light, wearing a dark coat over a
  dark sweater. A hard pose, deliberately.
- Garment: `fixtures/garment_hoodie_1977.jpg` — grey hooded sweatshirt
  on a hanger, studio backdrop, "1977" chest print, kangaroo pocket, raglan
  sleeves. A clean product shot with real structure to lose.
- Both passed a VLM pre-flight check for framing and garment clarity.

Same inputs, same A10G, same ~$0.01. CatVTON via the production pipeline; Leffa via
`src/bakeoff.py::leffa_hoodie` (`out/leffa_hoodie.png`), 30 steps,
guidance 2.5, seed 42, `upper_body` mask.

## Result

| garment feature | CatVTON | Leffa |
|---|---|---|
| hood | **absent** | present, at the neckline |
| kangaroo pocket | **absent** | present, seam lines visible |
| "1977" chest print | illegible smudge | **clearly legible** |
| raglan sleeve seams | absent | visible |
| colour / fabric | generic grey knit | heathered sweatshirt |
| lighting | flat studio paste onto a warm scene | matched to the scene |
| face, glasses, hair | preserved | preserved |
| raised arm | preserved | preserved |
| seated lean (hand on booth) | preserved | **altered** — became hand on hip |
| background | table repainted brown (mask overran torso) | preserved |

CatVTON rendered *a grey top*. Leffa rendered *that hoodie*. For a try-on
product the second is the function; the first is a failure that reports
`done`.

The one regression is pose. Independent benchmarking (ionio.ai, 160 pairs,
Dec 2026) reads the same way: CatVTON "flattens textures into generic
surfaces" but is "the only model you can trust to preserve a non-standard
pose." Garment identity is what a user is asking for; the lean is the
trade. Both engines stay on the image so this can be routed per garment
later rather than relitigated.

## Why not the alternatives

- **Decart Lucy** (the Anywear engine): sign-ups closed as of 2026-12-23.
  Also $0.04/s of video with no still mode — ~4× this cost per try-on at
  best, and ~$1.20/min for the realtime path.
- **Gemini image models**: free-tier image quota is `limit: 0`; needs
  billing. ~$0.04/image. Untested here.
- **FASHN VTON v1.5**: Apache-2.0, open weights, 972M params, ~8GB VRAM,
  independently rated above Leffa on complex fabric. Output is 576×864
  (lower than Leffa's 768×1024). Worth one bake-off on this same pair; not
  run yet. `src/bakeoff.py::fashn_hoodie` is the intended entrypoint.
- **Fine-tuning CatVTON**: already measured — a rank-64 LoRA at 5,200 steps
  moved the hem 16px. Base priors don't move for this budget. See
  `docs/2026-12-19-thigh-mask-diagnosis.md`.

## Post-deploy verification (2026-12-23)

Through the production pipeline, all three jobs completed without error:

| job | render | result |
|---|---|---|
| hoodie, cold container | 56s | hood, pocket, raglan seams, "1977" legible |
| studio cardigan, warm | 31s | garment correct; **light streaks along the leggings' outer edges** |
| hoodie, warm | 61s | near-identical to the cold render (fixed seed) |

The cardigan streaks are where the `upper_body` agnostic mask touches the
leg silhouette and the model repaints a thin band. CatVTON's leggings on
the same pair were clean. Minor, visible, and a real regression on the
easy case — worth a mask-dilation or protect-legs check before it is
called polished. Not a reason to hold the swap.

## Caveat

n=1 pair for the decision, plus the earlier kurta measurements (sleeves and
embroidery preserved where CatVTON flattened them). The hoodie result was
decisive enough to ship on; it is not a benchmark. Post-deploy verification re-renders this pair and the studio cardigan pair
through the production pipeline.
