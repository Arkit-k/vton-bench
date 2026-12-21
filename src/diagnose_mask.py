"""One-off diagnostic, not part of the shipped pipeline (task: "why did
the thigh mask not move the geometry metric"). Renders the stock
`AutoMasker` 'upper' mask and `src/thigh_mask.py`'s thigh-covering mask
for the same base person side by side, overlaid on the photo, and
reports each mask's pixel bounding box / area so the two can be compared
numerically as well as visually. Does not change any shipped file.

`modal run src/diagnose_mask.py::diagnose`
"""

from __future__ import annotations

import io
from pathlib import Path

import modal

from train.modal_train import DATA_DIR, WEIGHTS_DIR, _load_masker, data_volume, train_image, weights_volume

app = modal.App("vton-bench-mask-diagnosis")

_REPO_ROOT = Path(__file__).parent.parent
_OUT_DIR = _REPO_ROOT / "train" / "out"
_BENCH_FIXTURES_DIR = _REPO_ROOT / "bench" / "fixtures"


@app.function(
    image=train_image,
    gpu="A10G",
    timeout=600,
    volumes={WEIGHTS_DIR: weights_volume},
)
def diagnose_batch(person_bytes: bytes) -> dict:
    import numpy as np
    from PIL import Image

    from train.thigh_mask import thigh_covering_mask

    masker = _load_masker()
    person = Image.open(io.BytesIO(person_bytes)).convert("RGB")

    pre = masker.preprocess_image(person)
    stock_mask = masker.cloth_agnostic_mask(
        pre["densepose"], pre["schp_lip"], pre["schp_atr"], part="upper"
    )
    # use the public staticmethod the same way AutoMasker.__call__ does
    long_mask = thigh_covering_mask(pre["densepose"], pre["schp_lip"], pre["schp_atr"])

    def overlay(mask_img):
        base = np.array(person).astype(np.float32)
        m = (np.array(mask_img) > 127).astype(np.float32)[..., None]
        red = np.zeros_like(base)
        red[..., 0] = 255
        blended = base * (1 - 0.5 * m) + red * (0.5 * m)
        return Image.fromarray(blended.astype(np.uint8))

    def bbox(mask_img):
        arr = np.array(mask_img) > 127
        rows = np.where(arr.any(axis=1))[0]
        cols = np.where(arr.any(axis=0))[0]
        if rows.size == 0:
            return {"area": 0, "row_min": None, "row_max": None}
        return {
            "area": int(arr.sum()),
            "row_min": int(rows.min()),
            "row_max": int(rows.max()),
            "col_min": int(cols.min()),
            "col_max": int(cols.max()),
            "image_h": arr.shape[0],
        }

    stock_overlay = overlay(stock_mask)
    long_overlay = overlay(long_mask)

    def to_bytes(img):
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    return {
        "stock_bbox": bbox(stock_mask),
        "long_bbox": bbox(long_mask),
        "stock_overlay_png": to_bytes(stock_overlay),
        "long_overlay_png": to_bytes(long_overlay),
        "stock_mask_png": to_bytes(stock_mask),
        "long_mask_png": to_bytes(long_mask),
    }


@app.local_entrypoint()
def diagnose(person_path: str = "bench/fixtures/person_women_049713.jpg"):
    _OUT_DIR.mkdir(exist_ok=True)
    person_bytes = (_REPO_ROOT / person_path).read_bytes()
    result = diagnose_batch.remote(person_bytes)

    print("stock (upper) mask bbox:", result["stock_bbox"])
    print("thigh-covering mask bbox:", result["long_bbox"])

    (_OUT_DIR / "mask_stock_overlay.png").write_bytes(result["stock_overlay_png"])
    (_OUT_DIR / "mask_long_overlay.png").write_bytes(result["long_overlay_png"])
    (_OUT_DIR / "mask_stock_raw.png").write_bytes(result["stock_mask_png"])
    (_OUT_DIR / "mask_long_raw.png").write_bytes(result["long_mask_png"])
    print("wrote train/out/mask_stock_overlay.png, mask_long_overlay.png, "
          "mask_stock_raw.png, mask_long_raw.png")


# ---------------------------------------------------------------------------
# v2 (2026-12-19): re-run the mask-vs-render boundary check against the
# rank-64/1,330-pair LoRA, on the SAME person/garment pair and the SAME
# measurement method as the v1 diagnosis
# (docs/2026-12-19-thigh-mask-diagnosis.md), so the
# only variable that changed is the checkpoint. v1's numbers on this exact
# photo: thigh-mask row_max=571, v1-LoRA garment_bottom_row=520, gap=51px.
# ---------------------------------------------------------------------------


@app.function(
    image=train_image,
    gpu="A10G",
    timeout=900,
    volumes={WEIGHTS_DIR: weights_volume, DATA_DIR: data_volume},
)
def render_and_measure_v2(person_bytes: bytes, garment_bytes: bytes, lora_path: str) -> dict:
    import numpy as np
    from PIL import Image, ImageDraw
    from rembg import remove

    from train.geometry_metric import compute_geometry_metrics_from_image
    from train.modal_train import RESULT_SIZE, _infer, _load_pipeline
    from train.thigh_mask import thigh_covering_mask

    masker = _load_masker()
    person = Image.open(io.BytesIO(person_bytes)).convert("RGB")

    # Same garment-background-strip step render_owner_kurta uses, so the
    # "after" render here is directly comparable to the v1 renders.
    cut = remove(garment_bytes)
    garment = Image.open(io.BytesIO(cut)).convert("RGBA")
    flat = Image.new("RGBA", garment.size, (255, 255, 255, 255))
    flat.alpha_composite(garment)
    garment = flat.convert("RGB")

    base_pipeline = _load_pipeline(lora_path=None)
    before = _infer(base_pipeline, masker, person, garment, use_long_mask=False)

    lora_pipeline = _load_pipeline(lora_path=lora_path)
    after = _infer(lora_pipeline, masker, person, garment, use_long_mask=True)

    before_metrics = compute_geometry_metrics_from_image(masker, before)
    after_metrics = compute_geometry_metrics_from_image(masker, after)

    # Thigh mask's own lower boundary on this person, resized to the
    # render's own resolution exactly as the v1 diagnosis did (mask is
    # computed at the parser's own resolution, render is RESULT_SIZE).
    pre = masker.preprocess_image(person)
    mask_long = thigh_covering_mask(pre["densepose"], pre["schp_lip"], pre["schp_atr"])
    mask_arr = np.array(mask_long) > 127
    mask_rows = np.where(mask_arr.any(axis=1))[0]
    mask_row_max_native = int(mask_rows.max())
    mask_row_max = int(round(mask_row_max_native * RESULT_SIZE[1] / mask_arr.shape[0]))

    overlay = after.convert("RGB").resize(RESULT_SIZE).copy()
    draw = ImageDraw.Draw(overlay)
    draw.line([(0, mask_row_max), (overlay.width, mask_row_max)], fill=(0, 0, 255), width=3)
    garment_bottom_row = after_metrics.garment_bottom_row
    if garment_bottom_row is not None:
        draw.line(
            [(0, garment_bottom_row), (overlay.width, garment_bottom_row)],
            fill=(255, 255, 0),
            width=3,
        )

    def to_png(img):
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return buf.getvalue()

    return {
        "before_hem_position": before_metrics.hem_position,
        "before_garment_bottom_row": before_metrics.garment_bottom_row,
        "after_hem_position": after_metrics.hem_position,
        "after_garment_bottom_row": after_metrics.garment_bottom_row,
        "mask_row_max": mask_row_max,
        "gap_px": (
            None if garment_bottom_row is None else mask_row_max - garment_bottom_row
        ),
        "before_png": to_png(before),
        "after_png": to_png(after),
        "overlay_png": to_png(overlay),
    }


@app.local_entrypoint()
def diagnose_v2(
    lora_ckpt: str = f"{DATA_DIR}/checkpoints_v2/latest.pt",
    person_path: str = "bench/fixtures/person_women_049713.jpg",
    garment_path: str = "bench/fixtures/garment_kurta_cream_gold_user_crop.jpg",
):
    import json

    _OUT_DIR.mkdir(exist_ok=True)
    person_bytes = (_REPO_ROOT / person_path).read_bytes()
    garment_bytes = (_REPO_ROOT / garment_path).read_bytes()

    result = render_and_measure_v2.remote(person_bytes, garment_bytes, lora_ckpt)

    print(f"before (stock mask, base weights): hem_position={result['before_hem_position']} "
          f"garment_bottom_row={result['before_garment_bottom_row']}")
    print(f"after  (thigh mask, v2 LoRA):       hem_position={result['after_hem_position']} "
          f"garment_bottom_row={result['after_garment_bottom_row']}")
    print(f"thigh-mask lower boundary row (this photo): {result['mask_row_max']}")
    print(f"mask-vs-render gap (px): {result['gap_px']}")

    (_OUT_DIR / "owner_kurta_before_v2.png").write_bytes(result["before_png"])
    (_OUT_DIR / "owner_kurta_after_v2.png").write_bytes(result["after_png"])
    (_OUT_DIR / "mask_vs_render_boundary_v2.png").write_bytes(result["overlay_png"])
    (_OUT_DIR / "geometry_metrics_v2.json").write_text(json.dumps(
        {k: v for k, v in result.items() if not k.endswith("_png")}, indent=2
    ))
    print("wrote train/out/owner_kurta_before_v2.png, owner_kurta_after_v2.png, "
          "mask_vs_render_boundary_v2.png, geometry_metrics_v2.json")
