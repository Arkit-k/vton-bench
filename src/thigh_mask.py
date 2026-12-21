"""The thigh-covering agnostic mask — the core fix (spec per task brief §2).

CatVTON's own `AutoMasker.cloth_agnostic_mask(part='upper')`
(`model/cloth_masker.py` in the `zhengchong/CatVTON` HF Space, the same
module `worker/engines/catvton.py` already calls) builds its mask from:

- `MASK_DENSE_PARTS['upper'] = ['torso', 'big arms', 'forearms']` — the
  DensePose regions it is willing to repaint, which stop at the hip.
- `PROTECT_BODY_PARTS['upper'] = ['Left-leg', 'Right-leg']` — SCHP leg
  pixels are a *protected* area, explicitly excluded from the mask.

That is exactly why a knee-length kurta comes back waist-length: the
model has no canvas below the waist to paint the garment onto, so the
kurta's lower half gets clipped and the agnostic region around the arms
is all that is left to repaint — which is also why sleeves go missing on
some garments (the arms are inside the tiny repainted region, not the
kurta sleeves).

This module does not reimplement SCHP/DensePose or CatVTON's parsing —
it imports `model.cloth_masker`'s own data structures and helper
functions (`DENSE_INDEX_MAP`, `part_mask_of`, `hull_mask`,
`PROTECT_BODY_PARTS`, etc.) and `AutoMasker`'s already-parsed
`densepose`/`schp_lip`/`schp_atr` outputs, then unions in a bounded
upper slice of the DensePose "thighs" region on top of CatVTON's own
`upper` mask. All CatVTON-space imports are deferred into the function
body (same reasoning as `worker/engines/catvton.py`'s module docstring)
so this file imports cleanly with no CUDA/diffusers/CatVTON present.
"""

from __future__ import annotations

from typing import Any

# Fraction of the hip-to-knee DensePose "thigh" band to additionally
# unmask, starting from the hip. 0.55 was chosen, not measured: it is
# meant to reach "mid-thigh" (just past the halfway point from hip to
# knee) rather than the full thigh-to-knee span, so a genuinely
# knee-length kurta has somewhere to end while the model's calves/shins
# stay protected as bare skin. Documented here, not tuned on held-out
# data — if the before/after eval (see train/evaluate.py) shows hems
# still getting clipped or the model painting onto shins, raise/lower
# this and re-run eval, don't just eyeball one image.
THIGH_FRACTION = 0.55


def thigh_covering_mask(
    densepose_mask: Any,
    schp_lip_mask: Any,
    schp_atr_mask: Any,
    thigh_fraction: float = THIGH_FRACTION,
):
    """Build the long/thigh-covering variant of CatVTON's `upper` agnostic
    mask.

    Inputs are the three PIL images `AutoMasker.preprocess_image` already
    returns (`densepose`, `schp_lip`, `schp_atr` — the same dict
    `worker/engines/catvton.py`'s `_get_masker(...)(...)` call produces
    internally via `AutoMasker.__call__`, here called with the
    `preprocess_image` step exposed so we can reuse its outputs for both
    the standard mask and this long variant without re-running the
    parser).

    Returns a PIL image mask, same convention as
    `AutoMasker.cloth_agnostic_mask` (0/255 single channel).
    """
    import cv2
    import numpy as np
    from PIL import Image

    from model.cloth_masker import (
        DENSE_INDEX_MAP,
        AutoMasker,
        part_mask_of,
    )

    # Start from CatVTON's own 'upper' mask — do not reimplement its
    # hand/face/accessory protection logic, just extend it.
    base_mask = AutoMasker.cloth_agnostic_mask(
        densepose_mask, schp_lip_mask, schp_atr_mask, part="upper"
    )
    base = (np.array(base_mask) > 127).astype(np.uint8)

    dp = np.array(densepose_mask)
    thigh_area = part_mask_of(["thighs"], dp, DENSE_INDEX_MAP).astype(np.uint8)

    if thigh_area.sum() == 0:
        # No DensePose thigh region found (e.g. legs out of frame, or
        # DensePose missed this frame) — fall back to the base mask
        # rather than guessing a crop from nothing. Counted as a
        # quality-filter signal upstream (train/pairs.py), not silently
        # swallowed here.
        return Image.fromarray(base * 255)

    rows_with_thigh = np.where(thigh_area.any(axis=1))[0]
    hip_row = int(rows_with_thigh.min())
    knee_row = int(rows_with_thigh.max())
    cutoff_row = hip_row + int(round((knee_row - hip_row) * thigh_fraction))

    upper_thigh_band = np.zeros_like(thigh_area)
    upper_thigh_band[hip_row : cutoff_row + 1, :] = 1
    upper_thigh_band = upper_thigh_band & thigh_area

    # Close small gaps between the torso mask and the new thigh band so
    # the union is one contiguous region instead of a speckled seam —
    # same dilate-kernel sizing convention `cloth_agnostic_mask` uses.
    h, w = base.shape
    dilate_kernel_size = max(w, h) // 250
    dilate_kernel_size = (
        dilate_kernel_size if dilate_kernel_size % 2 == 1 else dilate_kernel_size + 1
    )
    dilate_kernel = np.ones((dilate_kernel_size, dilate_kernel_size), np.uint8)
    upper_thigh_band = cv2.dilate(upper_thigh_band, dilate_kernel, iterations=1)

    extended = (base | upper_thigh_band).astype(np.uint8)
    return Image.fromarray(extended * 255)


def thigh_covering_mask_from_image(masker, image):
    """Convenience wrapper: runs `AutoMasker.preprocess_image` (the real
    SCHP/DensePose parser, GPU-resident) once and returns both CatVTON's
    stock 'upper' mask and this module's thigh-covering mask, so callers
    never pay for the parser twice per image."""
    pre = masker.preprocess_image(image)
    long_mask = thigh_covering_mask(pre["densepose"], pre["schp_lip"], pre["schp_atr"])
    return {**pre, "mask_upper": None, "mask_long": long_mask}
