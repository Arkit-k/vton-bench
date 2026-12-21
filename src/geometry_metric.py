"""Garment-geometry metric for rendered try-on images (task brief: "make
the geometric failure measurable").

Why this exists: `src/benchmark.py`'s `evaluate()` measures LPIPS on
*self-reconstruction* -- the garment card and target are parsed from the
same photo, so the model is scored on rebuilding a photo it was
effectively shown. That rewards texture/color fidelity and says nothing
about whether the garment's silhouette is right. The LoRA fine-tune that
improved LPIPS 40%/33% (ethnic/Western, see
`docs/2026-12-18-ethnic-finetune.md`) also made
the user-supplied kurta render with the wrong geometry -- hip-length instead
of knee-length, distorted shoulders, floating sleeve artifacts
(`train/out/owner_kurta_before_after.png`) -- and LPIPS never saw it.

This module scores a *rendered* image's garment silhouette, normalized to
that image's own body landmarks (shoulder/hip/knee), so it is comparable
across people, crops, and image sizes rather than counting raw pixels.

Reuse, not reimplementation (same convention as `src/thigh_mask.py`):
this module never re-parses an image. It takes the three PIL images
`AutoMasker.preprocess_image()` returns (`densepose`, `schp_lip`,
`schp_atr`) and reuses `model.cloth_masker`'s own `DENSE_INDEX_MAP`,
`ATR_MAPPING`, `LIP_MAPPING`, `part_mask_of` -- the same parser outputs
and label tables `src/thigh_mask.py` and `train/pairs.py` already use --
plus `train/pairs.py`'s own `GARMENT_LABELS_LIP`/`GARMENT_LABELS_ATR`
constants for "what counts as garment pixels", so the garment definition
used here matches the one used to build training pairs.

All CatVTON-space imports (`model.cloth_masker`) are deferred into
function bodies so this file imports cleanly with no CUDA/diffusers/
CatVTON present, same reasoning as `thigh_mask.py` and `pairs.py`.

---

What this metric measures (and how to read the numbers):

- **hem_position** -- the primary number. A piecewise-linear scale over
  the body's own shoulder/hip/knee landmarks: 0.0 = garment ends at the
  shoulder (no garment), 1.0 = ends exactly at the hip, 2.0 = ends
  exactly at the knee. Values between 1 and 2 are "between hip and
  knee"; above 2 is below-knee; below 1 is a crop-top-style truncation
  above the hip.
- **coverage_ratio** -- garment pixel area, normalized by the square of
  the shoulder-to-hip pixel distance (a body-scale unit, not a raw pixel
  count). Catches a garment rendered as a thin sliver or a garment that
  floods far outside the body silhouette.

Both numbers are read off `GARMENT_LABELS_LIP`/`GARMENT_LABELS_ATR`
pixels in the SCHP parse of the *rendered* image.

**Known failure mode, not silently hidden**: when the rendered garment
and the legwear beneath it are close in colour/texture (a common Indian
ethnic-wear palette -- cream-on-cream, white-on-white), SCHP's own
"Upper-clothes"/"Dress" labelling can merge the two into one region,
which *inflates* `hem_position`/`coverage_ratio` for exactly the renders
where the garment was actually truncated. Confirmed on 3 images
(`ethnic_garment_kurta_men_kurta_cream.png`,
`ethnic_garment_kurta_men_kurta_gold.png`,
`ethnic_garment_kurta_women_kurti_white.png` -- visually hip-length,
scored 1.7-1.8 i.e. "near knee" by this metric) -- see
`docs/2026-12-19-geometry-metric.md`. Three
different automatic fixes were tried (a per-row colour-derivative
boundary search, a two-window block-step change-point detector, and a
leg-silhouette-split detector) and all three were rejected after
testing: each either failed to correct the known-bad cases, or corrupted
the one already-validated case
(`owner_kurta_before.png`/`owner_kurta_after.png`) by finding a false
boundary inside that garment's own sheer/gradient fabric shading. This
module reports the raw, uncorrected SCHP-based number and documents the
failure mode in the benchmark doc rather than shipping an unvalidated
"fix" -- do not trust `hem_position`/`coverage_ratio` on a same-tone
garment-over-legwear render without an independent (e.g. human) check.

**The actual fix used for this project's own evaluation renders is not
in this file.** The merge only happens when the rendered garment and the
rendered *legwear* share a tone -- and the legwear is a property of
whichever base person fixture the render used, which this project
chooses for its own evaluation set. Re-rendering the same garments onto
a base person with contrasting legwear (`bench/fixtures/
person_women_049713.jpg` -- black leggings -- instead of
`person_men_yifeng.png`'s cream shorts) removed the merge entirely with
no change to this module: all 5 re-checked ethnic cases read
consistently hip-length (0.97-1.25) instead of the previous mix of
correct and falsely-inflated numbers (see the benchmark doc's "Revision
3"). **This is an evaluation-harness fix, not a metric fix: a real
user's own photo in a monochrome kurta-and-matching-pyjama -- a normal
case, not an edge case -- defeats this measurement exactly as before.**
Do not point this metric at arbitrary user photos and trust
`hem_position` on a same-tone outfit; it is only trustworthy here
because this project controls which base person its own evaluation
renders use.

**Symmetry and fragmentation were removed.** An earlier version of this
module also reported left/right symmetry and connected-component
fragmentation, meant to catch the "after" render's floating one-sided
sleeve artifact. Tested against that exact case: both numbers barely
moved (symmetry 0.986->0.953, components 1->1) because the floating
sleeve stays pixel-adjacent to the main torso blob in the 2D silhouette
even though it reads as visually "floating". Unable to validate either
number as separating a known-good from a known-bad case, so both were
dropped rather than shipped unvalidated -- see the benchmark doc.

What this metric explicitly does NOT measure (do not over-read it):

- Colour accuracy, print/embroidery fidelity, or fabric realism -- it
  never looks at RGB values inside the garment mask, only its shape.
- Whether the *correct* garment was rendered -- a geometrically perfect
  render of the wrong garment scores well here.
- Fit/drape quality within a correctly-shaped region (wrinkles, tension,
  physically correct cloth behavior).
- Anything about the person's face/identity preservation.
- Left/right symmetry or fragmentation of the garment region (removed,
  see above).
- Garment extent when the garment and legwear share a tone (known
  unreliable, see above).

It is a geometry-only instrument, built because the geometry failure
specifically was the one LPIPS missed. It should be read alongside LPIPS
(texture) and a human check (everything else), not as a replacement for
either.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from train.pairs import GARMENT_LABELS_ATR, GARMENT_LABELS_LIP

# DensePose region groups (model.cloth_masker.DENSE_INDEX_MAP) used as
# body landmarks. "torso" spans neck/shoulder to pelvis; "thighs" spans
# hip to knee; "legs" spans knee to ankle (per DENSE_INDEX_MAP's own
# grouping, read in model/cloth_masker.py -- not re-derived here).
_LANDMARK_DENSE_PARTS = {
    "torso": ["torso"],
    "thighs": ["thighs"],
    "legs": ["legs"],
}


@dataclass
class GeometryMetrics:
    ok: bool
    reason: str | None = None  # populated iff not ok
    hem_position: float | None = None  # 0=shoulder, 1=hip, 2=knee
    coverage_ratio: float | None = None  # garment area / (shoulder-hip dist)^2
    # Debug/audit fields -- the raw rows and pixel counts the ratios above
    # were computed from, so a reviewer can sanity-check this without
    # re-running the parser.
    shoulder_row: int | None = None
    hip_row: int | None = None
    knee_row: int | None = None
    garment_bottom_row: int | None = None
    garment_pixel_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _row_extent(mask):
    import numpy as np

    rows = np.where(mask.any(axis=1))[0]
    if rows.size == 0:
        return None
    return int(rows.min()), int(rows.max())


def compute_geometry_metrics(densepose_mask, schp_lip_mask, schp_atr_mask) -> GeometryMetrics:
    """Pure, GPU-free: takes the three PIL images `AutoMasker.
    preprocess_image()` returns and scores the garment silhouette already
    visible in them. Does not run SCHP/DensePose itself -- same
    division of labor as `src/thigh_mask.py`'s `thigh_covering_mask`.

    Works on any image this parser can run on -- a rendered try-on, or a
    plain on-model photo (e.g. for comparing a garment's own source
    photo's hem position to a render's), as long as hip/knee landmarks
    are visible in frame."""
    import numpy as np

    from model.cloth_masker import ATR_MAPPING, DENSE_INDEX_MAP, LIP_MAPPING, part_mask_of

    dp = np.array(densepose_mask)
    lip = np.array(schp_lip_mask)
    atr = np.array(schp_atr_mask)

    torso = part_mask_of(_LANDMARK_DENSE_PARTS["torso"], dp, DENSE_INDEX_MAP).astype(bool)
    thighs = part_mask_of(_LANDMARK_DENSE_PARTS["thighs"], dp, DENSE_INDEX_MAP).astype(bool)
    legs = part_mask_of(_LANDMARK_DENSE_PARTS["legs"], dp, DENSE_INDEX_MAP).astype(bool)

    torso_extent = _row_extent(torso)
    if torso_extent is None:
        return GeometryMetrics(ok=False, reason="no_torso_detected")
    shoulder_row, torso_bottom_row = torso_extent

    thigh_extent = _row_extent(thighs)
    leg_extent = _row_extent(legs)
    if thigh_extent is None and leg_extent is None:
        return GeometryMetrics(
            ok=False,
            reason="no_hip_or_knee_landmark",
            shoulder_row=shoulder_row,
        )

    # hip_row: average of torso-bottom and thigh-top when both are
    # present (they should nearly coincide at the pelvis); fall back to
    # whichever single landmark is available if the other region wasn't
    # detected (e.g. occluded/cropped legs).
    if thigh_extent is not None:
        hip_row = int(round((torso_bottom_row + thigh_extent[0]) / 2))
    else:
        hip_row = torso_bottom_row

    # knee_row: average of thigh-bottom and leg-top when both present,
    # else whichever is available.
    if thigh_extent is not None and leg_extent is not None:
        knee_row = int(round((thigh_extent[1] + leg_extent[0]) / 2))
    elif thigh_extent is not None:
        knee_row = thigh_extent[1]
    else:
        knee_row = leg_extent[0]

    if knee_row <= hip_row or hip_row <= shoulder_row:
        return GeometryMetrics(
            ok=False,
            reason="degenerate_landmarks",
            shoulder_row=shoulder_row,
            hip_row=hip_row,
            knee_row=knee_row,
        )

    shoulder_hip_dist = hip_row - shoulder_row  # body-scale unit

    garment = part_mask_of(GARMENT_LABELS_LIP, lip, LIP_MAPPING) | part_mask_of(
        GARMENT_LABELS_ATR, atr, ATR_MAPPING
    )
    garment = garment.astype(bool)
    garment_pixels = int(garment.sum())
    if garment_pixels == 0:
        return GeometryMetrics(
            ok=False,
            reason="no_garment_detected",
            shoulder_row=shoulder_row,
            hip_row=hip_row,
            knee_row=knee_row,
        )

    garment_extent = _row_extent(garment)
    _, garment_bottom_row = garment_extent

    if garment_bottom_row <= hip_row:
        hem_position = (garment_bottom_row - shoulder_row) / shoulder_hip_dist
    else:
        hem_position = 1.0 + (garment_bottom_row - hip_row) / (knee_row - hip_row)

    coverage_ratio = garment_pixels / (shoulder_hip_dist**2)

    return GeometryMetrics(
        ok=True,
        hem_position=float(hem_position),
        coverage_ratio=float(coverage_ratio),
        shoulder_row=shoulder_row,
        hip_row=hip_row,
        knee_row=knee_row,
        garment_bottom_row=int(garment_bottom_row),
        garment_pixel_count=garment_pixels,
    )


def compute_geometry_metrics_from_image(masker, image) -> GeometryMetrics:
    """Convenience wrapper: runs the real GPU parser
    (`AutoMasker.preprocess_image`) once on an image and scores it.
    `masker` is a loaded `model.cloth_masker.AutoMasker` instance --
    same calling convention as `src/thigh_mask.py`'s
    `thigh_covering_mask_from_image`."""
    pre = masker.preprocess_image(image)
    return compute_geometry_metrics(pre["densepose"], pre["schp_lip"], pre["schp_atr"])


# ---------------------------------------------------------------------------
# Modal runner (parser needs GPU) -- follows src/benchmark.py's pattern.
# ---------------------------------------------------------------------------

import modal  # noqa: E402 - after the GPU-free logic above, by design

from train.modal_train import WEIGHTS_DIR, _load_masker, train_image, weights_volume

app = modal.App("vton-bench-geometry")


@app.function(
    image=train_image,
    gpu="A10G",
    timeout=900,
    volumes={WEIGHTS_DIR: weights_volume},
)
def measure_batch(images: dict[str, bytes]) -> dict[str, dict]:
    """Parses and scores every image in one container/GPU lifetime (one
    cold start, one SCHP/DensePose load) instead of one Modal call per
    image -- this is what keeps the validation run well under the $1
    budget."""
    import io

    from PIL import Image

    masker = _load_masker()
    results = {}
    for name, image_bytes in images.items():
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        metrics = compute_geometry_metrics_from_image(masker, image)
        results[name] = metrics.to_dict()
    return results


# Render -> source on-model fixture photo it was generated from (per
# bench/benchmark.py's `ethnic_check`: `out_path = OUT_DIR /
# f"ethnic_{g.stem}.png"` for each `bench/fixtures/garment_kurta_*.png`).
# Used only as an independent diagnostic cross-check (see `measure`'s
# docstring) -- NOT as a corrected measurement of the render itself.
# `cream_gold_user(_crop)` have no entry: their source is the user-supplied
# flat-lay photo of the garment alone (no person, no body landmarks), so
# no source-side hem_position is computable for them -- not a gap we
# filled in, a real absence of ground truth in the input.
_RENDER_TO_SOURCE_FIXTURE = {
    "ethnic_garment_kurta_men_dhoti_kurta.png": "person_men_dhoti_kurta.jpg",
    "ethnic_garment_kurta_men_kurta_cream.png": "person_men_kurta_cream.jpg",
    "ethnic_garment_kurta_men_kurta_gold.png": "person_men_kurta_gold.jpg",
    "ethnic_garment_kurta_women_kurti_green.png": "person_women_kurti_green.jpg",
    "ethnic_garment_kurta_women_kurti_white.png": "person_women_kurti_white.jpg",
}


@app.local_entrypoint()
def measure(paths: str = "", use_fixtures: bool = True, out_json: str = ""):
    """`modal run src/geometry_metric.py::measure` -- defaults to the
    task brief's exact validation set: the project owner-kurta before/after pair
    plus the 7 `ethnic_garment_*` renders. Pass `paths="a.png,b.png"` to
    score arbitrary files instead (then `use_fixtures` is ignored).

    Also parses the 5 original Wikimedia on-model source photos the
    5 non-owner `ethnic_garment_*` renders were generated from
    (`_RENDER_TO_SOURCE_FIXTURE`) and reports their own `hem_position` as
    `source_hem_position` -- an independent cross-check computed from a
    *different* image via the same landmark pipeline, not derived from
    the render at all. Read it as confirmation that the source garments
    really are knee-length (the attribution file already says so; this
    recomputes it), not as a corrected version of the render's own
    number -- the render's `hem_position` can read "near-knee" even when
    the render is actually hip-length, because the same SCHP merge that
    truncates the true hem also happens to make the number land close to
    what a correctly-rendered knee-length garment would read (see the
    module docstring and the benchmark doc). A source/render
    near-agreement does NOT mean the render is correct.
    """
    import json
    from pathlib import Path

    repo_root = Path(__file__).parent.parent
    targets: dict[str, Path] = {}

    if paths:
        for p in paths.split(","):
            p = p.strip()
            if p:
                targets[Path(p).name] = Path(p)
    elif use_fixtures:
        train_out = repo_root / "train" / "out"
        bench_out = repo_root / "bench" / "out"
        for name in ("owner_kurta_before.png", "owner_kurta_after.png"):
            targets[name] = train_out / name
        for p in sorted(bench_out.glob("ethnic_garment_*.png")):
            targets[p.name] = p

    source_targets: dict[str, Path] = {}
    if use_fixtures and not paths:
        fixtures_dir = repo_root / "bench" / "fixtures"
        for render_name, source_name in _RENDER_TO_SOURCE_FIXTURE.items():
            if render_name in targets:
                source_targets[f"source_for_{render_name}"] = fixtures_dir / source_name

    all_targets = {**targets, **source_targets}
    missing = [str(p) for p in all_targets.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing input files: {missing}")

    images = {name: path.read_bytes() for name, path in all_targets.items()}
    print(f"measuring {len(images)} image(s) on Modal (A10G, one container)...")
    results = measure_batch.remote(images)

    print(f"{'image':45s} {'hem_pos':>8s} {'coverage':>9s}  {'source_hem_pos':>15s}  reason")
    for name in targets:
        m = results[name]
        src_key = f"source_for_{name}"
        src = results.get(src_key)
        src_str = f"{src['hem_position']:.3f}" if src and src["ok"] else (src["reason"] if src else "n/a")
        if not m["ok"]:
            print(f"{name:45s} {'--':>8s} {'--':>9s}  {src_str:>15s}  {m['reason']}")
            continue
        print(
            f"{name:45s} {m['hem_position']:8.3f} {m['coverage_ratio']:9.4f}  {src_str:>15s}  "
        )

    if out_json:
        Path(out_json).write_text(json.dumps(results, indent=2))
        print(f"wrote {out_json}")
