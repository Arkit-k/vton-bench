# Model bake-off: does Leffa or IDM-VTON render knee-length garments where CatVTON refuses to?

**Status: ANSWERED for Leffa, BLOCKED for IDM-VTON.** Leffa measured, real
renders, real `hem_position` numbers. IDM-VTON did not produce a render
within budget/time and is reported as untested, per the task's explicit
instruction to prefer a fast, honest negative over a heroic dependency fix.

> **Amended after this document was first written.** The headline below was
> measured with a `dresses` mask, which does not on its own separate "Leffa
> lacks CatVTON's prior" from "Leffa fills whatever mask it is handed." A
> follow-up control run settles it, and changes the conclusion from a claim
> about *this model being better* to a claim about *where garment length
> lives*. See **Mask-obedience control** at the end; read it before quoting
> the 3.134.

**Headline finding: Leffa does not share CatVTON's hip-length prior.**
`hem_position` on the identical kurta/person pair that measured **1.244**
on CatVTON (`docs/2026-12-17-catvton-modal.md`)
measured **3.134** on Leffa — not just above the >1.5 threshold this task
set for "doesn't share the prior", but past 2.0 ("knee") entirely, into
the ankle-length end of the scale. This is not a CatVTON-family-wide
limitation. It is specific to CatVTON's own base weights/training data, at
least as far as this one other out-of-the-box model demonstrates.

## Setup

Ported from `src/benchmark.py`'s working, debugged CatVTON-on-Modal
harness into a new file, `src/bakeoff.py` — same weights volume
(`vton-bench-weights`), same fixtures dir, same "bake weights at
image-build time" pattern, same already-known gotcha (loop-built Modal
functions need an explicit unique `name=`, not hit again here because
these functions aren't built in a loop).

Fixtures (identical to the CatVTON run, so numbers are directly
comparable):
- Person: `fixtures/person_women_049713.jpg` (black leggings —
  contrasting tone to the kurta, avoiding SCHP's documented same-tone
  garment/legwear merge bug, per `src/geometry_metric.py`'s own
  revision notes).
- Garment (failing case): `fixtures/garment_kurta_cream_gold_user_crop.jpg`
  (the knee-length cream/gold kurta).
- Garment (Western control): `fixtures/garment_upper_21514384.jpg`
  (the Snoopy cardigan CatVTON renders correctly).

Measured with the existing, unmodified `src/geometry_metric.py`
(`hem_position`, `coverage_ratio`) — the same instrument, same landmark
convention, same known failure modes already documented there — run via
`modal run src/geometry_metric.py::measure --paths "..."`.

## Leffa

**Ported from `franciszzj/Leffa`'s own `app.py`** (the Gradio Space's
`LeffaPredictor` class) as closely as possible — this is the only
runnable reference; the repo's `train_xl.py`/root-level scripts are not a
usable inference API on their own. Dependencies pinned to match CatVTON's
own image (torch 2.4.0, diffusers 0.30.0, transformers 4.44.0) since
Leffa's own `requirements.txt` is unpinned and these versions are already
known to work in this environment.

One deliberate deviation from `app.py`'s hardcoded default: `vt_garment_type`
is passed as `"dresses"` for the kurta instead of `"upper_body"`. This
matters for what's actually being tested — the `"upper_body"` mask
category itself only exposes the torso region, which would truncate any
garment at the waist independent of the model's own generative behavior
(this is exactly the shape of bug `docs/
2026-12-19-thigh-mask-diagnosis.md` diagnosed for CatVTON's own mask
construction). Using `"dresses"` gives the model the full, unconstrained
agnostic region and asks whether *it*, not the mask, decides where the
garment ends — which is the actual question this bake-off is answering.
The Western cardigan control used `"upper_body"`, matching what it
actually is.

### Build issues (3 fixed, all one-line, all before any GPU cost)

1. **Python 3.10 unsupported** by Modal 1.7+ — bumped both new images to
   `python_version="3.11"`.
2. **`ModuleNotFoundError: matplotlib`** — Leffa's vendored
   `preprocess/openpose/annotator/openpose/util.py` imports `matplotlib`
   for its contour visualizer; not in Leffa's own dependency list because
   neither CatVTON (which doesn't vendor OpenPose at all) nor Leffa's
   `requirements.txt` lists it. Added `matplotlib` to the image.
3. Only pulled the VITON-HD-relevant files from `franciszzj/Leffa`'s 36.8GB
   HF repo (`allow_patterns` on `stable-diffusion-inpainting/`,
   `densepose/`, `schp/`, `humanparsing/`, `openpose/`,
   `virtual_tryon.pth`) — skips the unneeded 20.9GB `pose_transfer.pth`
   and 7.21GB `virtual_tryon_dc.pth`.

### Result

| image | hem_position | coverage_ratio |
|---|---|---|
| **CatVTON baseline** (`owner_kurta` pair, prior work) | **1.244** | n/a (not reported in that doc) |
| `bakeoff_leffa_kurta.png` (Leffa, same kurta/person) | **3.134** | 1.086 |
| `bakeoff_leffa_cardigan.png` (Leffa, Western control) | **0.973** | 0.557 |

Visual confirmation (`out/bakeoff_leffa_kurta.png`): the kurta
renders as a full-length, cream/gold-embroidered garment reaching the
ankles — not merely "past the knee" but past where the garment's own
source photo would place its hem on this body. `hem_position=3.134` sits
well above the knee mark (2.0) because the mask region (`"dresses"`
category) extended that far and the model filled essentially all of it
with garment fabric, the opposite of CatVTON's behavior (which filled
roughly half of a comparably-sized mask extension and left the rest as
bare legs — see `docs/2026-12-19-thigh-mask-diagnosis.md`
§3).

The Western control (`out/bakeoff_leffa_cardigan.png`) renders
correctly and lands at `hem_position=0.973` — within noise of "ends at
hip," matching what a cardigan actually looks like and confirming Leffa
isn't simply "renders every garment long." The model is responding to
what's actually being asked of it, not defaulting to one length
regardless of input.

**Caveat on comparability**: Leffa's `hem_position=3.134` was measured
with `vt_garment_type="dresses"` (full agnostic-region mask), while
CatVTON's `1.244` baseline used CatVTON's own `cloth_type="upper"`
mask construction. This is not an apples-to-apples mask comparison — it
is a deliberate, documented choice (see above) to test whether Leffa's
*model* carries the same truncation prior CatVTON's does, given room to
not truncate. It answers "does Leffa's prior truncate the garment" (no)
rather than "does Leffa behave identically to CatVTON under an identical
mask" (not tested here, and masks aren't the right lever to hold fixed
for this particular question — see `thigh_mask`/LoRA-diagnosis doc for
why extending the mask alone doesn't move CatVTON's number, i.e. the mask
isn't the bottleneck for CatVTON either).

### Cost

One A10G container, one cold start, both garments in a single container
lifetime (per `src/bakeoff.py::leffa_bakeoff`'s docstring reasoning,
same batching principle as CatVTON's own benchmark). `modal billing
summary` metered cost before this run: **$11.80**. After: **$11.86** —
**$0.06** for the full Leffa build + both renders.

## IDM-VTON — BLOCKED, reported untested

**Did not produce a render.** Five build/run attempts, each fixing one
concrete, named failure, in order:

1. Python 3.10 unsupported (same fix as Leffa).
2. `ModuleNotFoundError: av` — `gradio_demo/densepose/data/video/
   video_keyframe_dataset.py` imports `av` at module load time, just to
   register a video dataset class this bake-off never uses. Added `av`.
3. `ImportError: ...onnxruntime_pybind11_state...cannot enable executable
   stack as shared object requires: Invalid argument` — the repo's own
   pinned `onnxruntime==1.16.2` wheel has an ELF executable-stack flag
   Modal's container glibc rejects (a packaging-era binary-compat issue,
   not a version-compatibility one). Fixed by unpinning to a current
   `onnxruntime` build (same unpinned choice already made for Leffa).
4. `ModuleNotFoundError: matplotlib` — same vendored-OpenPose gap as
   Leffa (both repos share this exact preprocessing code). Added
   `matplotlib`.
5. `ModuleNotFoundError: skimage` — `preprocess/openpose/annotator/
   openpose/hand.py` imports `skimage.measure.label`. Added `scikit-image`.

After all five fixes, the image built cleanly and the GPU container
started, loaded the ~7B-parameter SDXL-based UNet/VAE/text-encoder stack
from `yisol/IDM-VTON`'s HF weights without error, and then failed on:

```
onnxruntime.capi.onnxruntime_pybind11_state.InvalidProtobuf:
[ONNXRuntimeError] : 7 : INVALID_PROTOBUF : Load model from
/root/idmvton_repo/ckpt/humanparsing/parsing_atr.onnx failed:
Protobuf parsing failed.
```

**Root cause, not a one-line fix**: IDM-VTON's own `Parsing`/`OpenPose`
classes (`preprocess/humanparsing/run_parsing.py`,
`preprocess/openpose/run_openpose.py`) take a GPU index (`Parsing(0)`,
matching `gradio_demo/app.py`'s own usage) and load their ONNX/`.pth`
checkpoints from a **repo-relative path** (`<repo>/ckpt/humanparsing/
parsing_atr.onnx`, `<repo>/ckpt/openpose/...`) that is not populated by
`git clone` (the file exists as an empty path in the repo tree) and is
not part of `yisol/IDM-VTON`'s HF *diffusers-format* weights snapshot
either (that snapshot is the SDXL pipeline's own subfolders — `unet`,
`vae`, `text_encoder`, `unet_encoder`, etc. — not the separate
human-parsing/openpose preprocessing checkpoints Leffa happens to bundle
inside its own HF repo under `humanparsing/`/`openpose/`). Finding and
wiring up the correct separate checkpoint source for these two files is a
new, unscoped task, not a fix in the same class as the five already
made.

**Decision: stop here, per the task's explicit instruction** ("if a model
will not run, report BLOCKED... do not spend hours fighting
dependencies — a clear negative delivered fast beats a heroic fix").
Five real, named, one-line fixes is reasonable debugging; a sixth fix
that requires locating an unlisted checkpoint source is where this
stops being "a clear negative delivered fast."

**Cost of the attempt**: every failure above occurred either during CPU
image-build (cheap, no GPU) or within seconds of GPU container start,
before the 30-step diffusion loop ever ran — i.e. before the expensive
part of the job. `modal billing summary` metered cost after all five
IDM-VTON attempts plus the Leffa run and both geometry-metric scoring
passes: **$11.90**, up from **$11.80** before any of this task's work —
**$0.10 total** for everything in this bake-off, Leffa included.

**IDM-VTON is reported as untested, not as "shares CatVTON's prior" or
"breaks it."** No claim is made about its rendering behavior.

## Does Leffa generalize past this one case?

Not fully answered by this bake-off — only one knee-length garment and
one person were tested, and `vt_garment_type="dresses"` was a deliberate,
non-default choice made specifically to avoid stacking the deck with a
torso-constrained mask (see Caveat above). What this bake-off does
establish: **the hip-length truncation is not an inevitable property of
diffusion-based virtual try-on in general.** At least one other
architecture, given the same inputs and an unconstrained mask, renders
the garment at its correct, full length. That reframes the project's
open question from "can CatVTON's prior be fine-tuned away" (already
answered no, twice, in prior work) to "is CatVTON the right base model
at all" — which is the more consequential finding here, independent of
whatever IDM-VTON would have shown.

## Renders

- `out/bakeoff_leffa_kurta.png` — Leffa, kurta, `hem_position=3.134`.
- `out/bakeoff_leffa_cardigan.png` — Leffa, Western control,
  `hem_position=0.973`.
- `out/bakeoff_leffa_metrics.json` — raw `measure_batch` output for
  both (includes `shoulder_row`/`hip_row`/`knee_row`/`garment_bottom_row`
  for independent verification).
- No IDM-VTON renders exist — the pipeline never completed a forward pass.

## Full hem_position table

| model | garment | hem_position | coverage_ratio | notes |
|---|---|---|---|---|
| CatVTON | kurta (knee-length, failing case) | **1.244** | n/a | baseline, prior work, hip-length (wrong) |
| Leffa | kurta (knee-length, failing case) | **3.134** | 1.086 | past knee into ankle-length; breaks the prior |
| Leffa | cardigan (Western control) | **0.973** | 0.557 | correct, ~hip-length, confirms model isn't "always long" |
| IDM-VTON | kurta | untested | untested | BLOCKED, see above |
| IDM-VTON | cardigan | untested | untested | BLOCKED, see above |


## Mask-obedience control (added after the main run)

The main run gave the kurta a `dresses` mask so the mask would not truncate
the garment before the model had a chance at it. That is the right call for
the question "does the model clamp at the hip" and the wrong call for
"therefore Leffa renders kurtas correctly" — a mask-obedient model handed a
dress mask produces an ankle-length garment whatever it knows about kurtas.
And indeed the 3.134 render is a jumpsuit: legwear and shoes repainted,
`coverage_ratio` 1.086.

So the same kurta, same person, same metric was re-run through `upper_body`
— the exact mask family CatVTON's 1.244 was measured on
(`src/bakeoff.py::leffa_control`):

| model | mask | `hem_position` | `garment_bottom_row` | landmark |
|---|---|---|---|---|
| CatVTON | upper-body + 69-row thigh extension | 1.244 | 520 | hip 502 |
| CatVTON | same, rank-64 LoRA, 5,200 steps | 1.265 | 536 | hip 502 |
| Leffa | `upper_body` | **1.043** | 495 | hip 488 |
| Leffa | `dresses` | **3.134** | 863 | knee 652 |
| Leffa | `upper_body`, Western cardigan | 0.973 | 479 | hip 490 |

Leffa spans **1.043 → 3.134** on a string change. CatVTON spans **1.244 →
1.265** on a 4× adapter and 5,200 training steps. The mask moves one model
roughly **100× further** than fine-tuning moved the other.

Legwear and shoes survive untouched under `upper_body` and are repainted
under `dresses`, which is what obedience to the mask looks like from the
outside.

### What this changes

1. The conclusion is not "Leffa is better at kurtas." It is that **garment
   length is a parameter in Leffa and a learned prior in CatVTON.** Only the
   second of those is expensive to move.
2. Neither stock mask is correct for a knee-length garment: `upper_body`
   truncates it to a top, `dresses` inflates it to a jumpsuit. The correct
   extent lies between them — which is where `src/thigh_mask.py` already
   sits. That method was measured as useless against CatVTON; it has not yet
   been tested against a model that honours masks, and that is the obvious
   next run.
3. The `>1.5` threshold this task set for "doesn't share the prior" turns out
   to be measuring the mask as much as the model. Any future comparison must
   hold the mask category fixed across models, or it is not comparing models.

### Limits

n=1 person, n=1 kurta, plus one Western control. This establishes that
CatVTON's hip prior is not a property of mask-based try-on in general. It
does not establish how well Leffa holds length across garments, body types,
or poses, and nothing here was run on a second person.
