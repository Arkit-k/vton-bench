"""Task 1 benchmark: CatVTON (stills) and CatV2TON (clips) on Modal.

STATUS: written but NEVER EXECUTED. The Modal workspace `<your-modal-workspace>`
returns `Error: Workspace ac-8lVHN4eaPqBxTCI27NKG7t has exceeded its spend
limit` on *every* remote call, including a trivial no-op CPU function with
zero GPU attached. This is an account-level billing block (dashboard "spend
limit" setting), not a code or dependency problem on our side, and it is not
fixable from inside this worktree. See
docs/2026-12-17-catvton-modal.md for the full BLOCKED
report. **No number in this file's docstrings has been measured** — raise the
spend limit in the Modal dashboard (Settings -> Billing) and then run this
module for real before trusting anything it prints.

Everything below follows the real CatVTON / CatV2TON inference API, inspected
from the official Hugging Face Space `zhengchong/CatVTON`
(model/pipeline.py, model/cloth_masker.py, app.py) and the model weights
repos `zhengchong/CatVTON`, `zhengchong/CatVTON-MaskFree`,
`zhengchong/CatV2TON` on the Hub. It has not been run.

Usage once unblocked:
    modal run bench/benchmark.py::run_still
    modal run bench/benchmark.py::measure
"""

import io
import json
import time
from pathlib import Path

import modal

# ---------------------------------------------------------------------------
# App + volume
# ---------------------------------------------------------------------------

app = modal.App("vton-bench")

# Caches HF downloads across builds/runs so cold starts measure model load,
# not the network — see brief's "Likely friction" note.
weights_volume = modal.Volume.from_name("vton-bench-weights", create_if_missing=True)
WEIGHTS_DIR = "/weights"

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
OUT_DIR = Path(__file__).parent.parent / "out"

GPUS = ["L4", "A10G"]
VARIANTS = ["maskfree", "maskbased"]  # decision 2 in the brief


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def _bake_weights():
    """Runs at image build time so weights are a baked layer, not a
    first-request download. Downloads both CatVTON variants' attention
    checkpoints plus the shared SD-inpainting base and VAE. CatVTON's own
    `auto_attn_ckpt_load` calls `snapshot_download` with these same repo ids,
    so pre-warming the HF cache here makes that call a local-disk hit."""
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id="booksforcharlie/stable-diffusion-inpainting")
    snapshot_download(repo_id="stabilityai/sd-vae-ft-mse")
    snapshot_download(repo_id="zhengchong/CatVTON")
    snapshot_download(repo_id="zhengchong/CatVTON-MaskFree")
    snapshot_download(repo_id="zhengchong/CatV2TON")


_base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.4.0",
        "torchvision==0.19.0",
        "diffusers==0.30.0",
        "transformers==4.44.0",
        "accelerate==0.33.0",
        "huggingface_hub==0.24.5",
        "opencv-python-headless",
        "pillow",
        "numpy<2",
        "scikit-image",
        "peft",
        "sentencepiece",
        "protobuf",
        "av",
    )
    # The CatVTON Space is the de facto reference implementation; its GitHub
    # repos (Zheng-Chong/CatVTON, Zheng-Chong/CatV2TON) no longer resolve
    # (confirmed 404 via the GitHub API during this task — see the
    # benchmark doc). model/pipeline.py, model/cloth_masker.py and utils.py
    # live in the Space repo instead.
    .run_commands(
        "git clone --depth 1 https://huggingface.co/spaces/zhengchong/CatVTON /root/catvton"
    )
    .env({"PYTHONPATH": "/root/catvton", "HF_HOME": f"{WEIGHTS_DIR}/hf"})
)

# Mask-free image: deliberately does NOT install detectron2. If the
# mask-free variant clears the quality bar (decision 2), this is the image
# that ships — no DensePose, no SCHP, no detectron2 build.
maskfree_image = _base_image.run_function(_bake_weights, volumes={WEIGHTS_DIR: weights_volume})

# Mask-based image: adds SCHP + DensePose (detectron2) for AutoMasker, per
# app.py's own startup path. This is the "painful build" the brief warns
# about — isolated to this image only, so the mask-free path never pays for
# it even to build the image.
maskbased_image = maskfree_image.pip_install(
    "fvcore", "cloudpickle", "omegaconf", "pycocotools"
).run_commands(
    "python -m pip install --no-build-isolation --no-deps "
    "git+https://github.com/facebookresearch/detectron2.git"
)


# ---------------------------------------------------------------------------
# Inference helpers (shared by still + video paths)
# ---------------------------------------------------------------------------

def _load_pipeline(variant: str, device: str = "cuda"):
    """IMPORTANT (found during this benchmark run, not in the original plan):
    "mask-free" in the real CatVTON Space is not "CatVTONPipeline fed a crude
    mask" -- it is a *different pipeline class*, CatVTONPix2PixPipeline,
    which takes no mask argument at all and concatenates person/condition
    latents on the channel dim instead of the height dim. The first version
    of this benchmark loaded CatVTONPipeline (the masked-inpainting
    architecture) with the CatVTON-MaskFree attention weights *and* a
    hand-drawn rectangle mask -- an architecture/weights mismatch that
    produced a flat mid-gray patch over the masked region on both L4 fp16
    and fp32 (see bench/out/smoke_maskfree_BROKEN.png and the benchmark doc).
    Fixed here to match app.py's actual submit_function_p2p path."""
    import torch

    if variant == "maskfree":
        from model.pipeline import CatVTONPix2PixPipeline

        return CatVTONPix2PixPipeline(
            base_ckpt="booksforcharlie/stable-diffusion-inpainting",
            attn_ckpt="zhengchong/CatVTON-MaskFree",
            attn_ckpt_version="mix",
            # fp16 produced a flat gray patch even after fixing the
            # pipeline-class bug above -- the documented "NaN in fp16 VAE
            # decode" failure mode for SD1.x-based pipelines (historically
            # fixed by --no-half-vae in A1111). Testing fp32 here.
            weight_dtype=torch.float32,
            device=device,
            skip_safety_check=True,  # benchmark fixtures only, not user content
        )

    from model.pipeline import CatVTONPipeline

    return CatVTONPipeline(
        base_ckpt="booksforcharlie/stable-diffusion-inpainting",
        attn_ckpt="zhengchong/CatVTON",
        attn_ckpt_version="mix",
        weight_dtype=torch.float16,
        device=device,
        skip_safety_check=True,
    )


def _auto_mask(person_img, cloth_type: str = "upper"):
    """Mask-based path: real SCHP + DensePose AutoMasker from the Space.
    densepose_ckpt/schp_ckpt are subfolders *inside* the zhengchong/CatVTON
    repo snapshot, not a separate top-level weights path (confirmed against
    the HF repo file listing and app.py's own repo_path construction)."""
    from huggingface_hub import snapshot_download
    from model.cloth_masker import AutoMasker

    repo_path = snapshot_download(repo_id="zhengchong/CatVTON")
    masker = AutoMasker(
        densepose_ckpt=f"{repo_path}/DensePose",
        schp_ckpt=f"{repo_path}/SCHP",
        device="cuda",
    )
    result = masker(person_img, cloth_type)
    return result["mask"]


def _run_one(person_bytes: bytes, garment_bytes: bytes, variant: str) -> tuple[bytes, dict]:
    import torch
    from PIL import Image

    torch.cuda.reset_peak_memory_stats()  # otherwise max_memory_allocated()
    # reports the high-water mark since container start, not this call's
    # peak -- bit for bit identical across two calls on a warm container is
    # what tipped us off to this bug during the fp16/fp32 diagnostic.

    timings: dict = {}
    t0 = time.perf_counter()
    pipeline = _load_pipeline(variant)
    timings["model_load_s"] = time.perf_counter() - t0

    person = Image.open(io.BytesIO(person_bytes)).convert("RGB")
    garment = Image.open(io.BytesIO(garment_bytes)).convert("RGB")

    t1 = time.perf_counter()
    mask = None if variant == "maskfree" else _auto_mask(person)
    timings["mask_s"] = time.perf_counter() - t1

    t2 = time.perf_counter()
    kwargs = dict(
        image=person,
        condition_image=garment,
        num_inference_steps=50,
        height=1024,
        width=768,
    )
    if mask is not None:
        kwargs["mask"] = mask
    result = pipeline(**kwargs)[0]
    torch.cuda.synchronize()
    timings["generate_s"] = time.perf_counter() - t2
    timings["peak_vram_bytes"] = torch.cuda.max_memory_allocated()

    buf = io.BytesIO()
    result.save(buf, format="PNG")
    return buf.getvalue(), timings


# ---------------------------------------------------------------------------
# Task 9b: inference optimisation matrix (mask-based, A10G only -- that's
# the shipping path per task 1/7b, so every lever here is tested against
# the configuration that actually matters, not the mask-free path).
# ---------------------------------------------------------------------------

def _run_one_opt(
    person_bytes: bytes,
    garment_bytes: bytes,
    *,
    num_inference_steps: int = 50,
    use_tiny_vae: bool = False,
    compile_unet: bool = False,
    repeat: int = 1,
) -> tuple[list[bytes], list[dict]]:
    """Generalized mask-based still runner for the task 9b optimisation
    matrix. Extends `_run_one` with the three cheap levers in cost order:
    step count, tiny VAE decoder, torch.compile on the UNet. `repeat` calls
    generate more than once inside the SAME container invocation so a
    compile's one-time graph-capture cost (cold) can be measured separately
    from its payoff on a second call (warm) without paying for a second
    cold container -- that second call is also how real traffic would see
    it: compile happens once per container lifetime, not once per request."""
    import torch
    from PIL import Image

    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    pipeline = _load_pipeline("maskbased")
    model_load_s = time.perf_counter() - t0

    tiny_vae_s = 0.0
    if use_tiny_vae:
        from diffusers import AutoencoderTiny

        t_vae = time.perf_counter()
        # madebyollin/taesd is the TAESD-class distilled decoder LiveMirror
        # (spec §10) and the brief both point at. Matches the SD1.x-family
        # base checkpoint CatVTON builds on (booksforcharlie/sd-inpainting).
        tiny_vae = AutoencoderTiny.from_pretrained(
            "madebyollin/taesd", torch_dtype=torch.float16
        ).to("cuda")
        pipeline.vae = tiny_vae
        tiny_vae_s = time.perf_counter() - t_vae
    model_load_s += tiny_vae_s

    compile_s = 0.0
    compile_failed: str | None = None
    if compile_unet:
        try:
            pipeline.unet = torch.compile(pipeline.unet, mode="reduce-overhead")
        except Exception as exc:  # noqa: BLE001 -- report, don't hide
            compile_failed = f"{type(exc).__name__}: {exc}"

    person = Image.open(io.BytesIO(person_bytes)).convert("RGB")
    garment = Image.open(io.BytesIO(garment_bytes)).convert("RGB")

    t1 = time.perf_counter()
    mask = _auto_mask(person)
    mask_s = time.perf_counter() - t1

    images: list[bytes] = []
    timings_list: list[dict] = []
    for i in range(repeat):
        t2 = time.perf_counter()
        # torch.compile's graph capture happens lazily on the first call
        # that actually hits the compiled module, not at torch.compile()
        # itself -- so iteration 0's generate_s is where that one-time
        # cost actually lands, not a separate "compile_s" bucket.
        result = pipeline(
            image=person,
            condition_image=garment,
            mask=mask,
            num_inference_steps=num_inference_steps,
            height=1024,
            width=768,
        )[0]
        torch.cuda.synchronize()
        generate_s = time.perf_counter() - t2
        if i == 0:
            compile_s = generate_s  # includes compile if compile_unet else just generate

        timings_list.append(
            {
                "model_load_s": model_load_s if i == 0 else 0.0,
                "mask_s": mask_s if i == 0 else 0.0,
                "generate_s": generate_s,
                "iteration": i,
                "num_inference_steps": num_inference_steps,
                "use_tiny_vae": use_tiny_vae,
                "compile_unet": compile_unet,
                "compile_failed": compile_failed,
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
            }
        )

        buf = io.BytesIO()
        result.save(buf, format="PNG")
        images.append(buf.getvalue())

    return images, timings_list


@app.function(
    image=maskbased_image,
    gpu="A10G",
    timeout=900,
    volumes={WEIGHTS_DIR: weights_volume},
)
def run_still_opt(
    person_bytes: bytes,
    garment_bytes: bytes,
    num_inference_steps: int = 50,
    use_tiny_vae: bool = False,
    compile_unet: bool = False,
    repeat: int = 1,
) -> tuple[list[bytes], list[dict]]:
    return _run_one_opt(
        person_bytes,
        garment_bytes,
        num_inference_steps=num_inference_steps,
        use_tiny_vae=use_tiny_vae,
        compile_unet=compile_unet,
        repeat=repeat,
    )


_OPT_PERSON = "person_men_yifeng.png"
_OPT_GARMENTS = {
    "snoopy": "garment_upper_21514384.jpg",  # fine-detail/print test
    "kurta": "garment_kurta_cream_gold_user_crop.jpg",  # ethnic-wear differentiator
}


@app.local_entrypoint()
def opt_baseline():
    """Task 9b step 1: clean baseline re-run at the exact current shipping
    settings (50 steps, fp16 UNet, native VAE, no compile), mask-based,
    A10G -- so every later configuration in this matrix is compared
    like-for-like against a number measured today, not task 1's number."""
    person_bytes = (FIXTURES_DIR / _OPT_PERSON).read_bytes()
    garment_bytes = (FIXTURES_DIR / _OPT_GARMENTS["snoopy"]).read_bytes()
    OUT_DIR.mkdir(exist_ok=True)
    images, timings = run_still_opt.remote(person_bytes, garment_bytes, 50, False, False, 1)
    (OUT_DIR / "opt_baseline_snoopy.png").write_bytes(images[0])
    print("baseline", json.dumps(timings))


@app.local_entrypoint()
def opt_steps_sweep():
    """Task 9b step 2: denoising step count sweep, on both the Snoopy
    detail fixture and the kurta (ethnic-wear differentiator). Judge
    quality by eye across bench/out/opt_steps_*.png -- record concretely
    where it breaks (texture goes flat, print smears, collar loses
    definition), not just 'quality drops'."""
    person_bytes = (FIXTURES_DIR / _OPT_PERSON).read_bytes()
    OUT_DIR.mkdir(exist_ok=True)
    for steps in (50, 30, 20, 15, 10):
        for label, fname in _OPT_GARMENTS.items():
            garment_bytes = (FIXTURES_DIR / fname).read_bytes()
            images, timings = run_still_opt.remote(person_bytes, garment_bytes, steps, False, False, 1)
            (OUT_DIR / f"opt_steps_{steps}_{label}.png").write_bytes(images[0])
            print(label, steps, json.dumps(timings))


@app.local_entrypoint()
def opt_tiny_vae(steps: int = 20):
    """Task 9b step 3: tiny VAE decoder (TAESD-class), at the step count
    chosen from opt_steps_sweep (default 20 -- adjust to match whatever
    the sweep actually recommends before relying on this default). Checks
    both fixtures: the Snoopy graphic is the fine-detail test, the kurta is
    the ethnic-wear check."""
    person_bytes = (FIXTURES_DIR / _OPT_PERSON).read_bytes()
    OUT_DIR.mkdir(exist_ok=True)
    for label, fname in _OPT_GARMENTS.items():
        garment_bytes = (FIXTURES_DIR / fname).read_bytes()
        images, timings = run_still_opt.remote(person_bytes, garment_bytes, steps, True, False, 1)
        (OUT_DIR / f"opt_tinyvae_{steps}_{label}.png").write_bytes(images[0])
        print(label, json.dumps(timings))


@app.local_entrypoint()
def opt_compile(steps: int = 20):
    """Task 9b step 4: torch.compile on the UNet, at the step count chosen
    from opt_steps_sweep. `repeat=2` in one container call so iteration 0's
    generate_s is the real cold figure (includes graph capture) and
    iteration 1's is the real warm figure (compiled graph reused) -- this
    is what a long-lived warm container would see on request 2+, and what
    a cold-started container pays once on request 1."""
    person_bytes = (FIXTURES_DIR / _OPT_PERSON).read_bytes()
    OUT_DIR.mkdir(exist_ok=True)
    for label, fname in _OPT_GARMENTS.items():
        garment_bytes = (FIXTURES_DIR / fname).read_bytes()
        images, timings = run_still_opt.remote(person_bytes, garment_bytes, steps, False, True, 2)
        for i, img in enumerate(images):
            (OUT_DIR / f"opt_compile_{steps}_{label}_iter{i}.png").write_bytes(img)
        print(label, json.dumps(timings))


# ---------------------------------------------------------------------------
# Modal functions — one per (gpu, snapshot) combination, built programmatically
# to avoid 8 near-identical copy-pasted blocks for stills alone.
# ---------------------------------------------------------------------------

_still_fns: dict[tuple[str, bool], modal.Function] = {}

for _gpu in GPUS:
    for _snapshot in (False, True):

        def _make_still_fn(gpu=_gpu, snapshot=_snapshot):
            def _run_still_impl(person_bytes: bytes, garment_bytes: bytes, variant: str) -> tuple[bytes, dict]:
                return _run_one(person_bytes, garment_bytes, variant)

            return app.function(
                # Mask-free image deliberately -- no detectron2 build. Per
                # decision 2, we don't pay for the SCHP/DensePose/detectron2
                # install matrix-wide; the mask-based comparison gets its
                # own single function (see _still_maskbased below) so that
                # cost is isolated and only paid once.
                image=maskfree_image,
                gpu=gpu,
                enable_memory_snapshot=snapshot,
                timeout=600,
                volumes={WEIGHTS_DIR: weights_volume},
                serialized=True,  # these are built in a loop, not module-global
                name=f"run_still_{gpu}_snapshot{snapshot}",  # serialized fns
                # built in a loop share a qualname and silently collide/
                # override each other without an explicit unique name
            )(_run_still_impl)

        _still_fns[(_gpu, _snapshot)] = _make_still_fn()

# Convenience aliases matching the brief's literal entry point name.
run_still = _still_fns[("L4", False)]

# Single dedicated mask-based still function (maskbased_image, which adds
# SCHP+DensePose/detectron2) -- built and billed only when decision 2's
# comparison is actually run, not matrix-wide.
@app.function(
    image=maskbased_image,
    gpu="L4",
    timeout=900,
    volumes={WEIGHTS_DIR: weights_volume},
)
def run_still_maskbased(person_bytes: bytes, garment_bytes: bytes) -> tuple[bytes, dict]:
    return _run_one(person_bytes, garment_bytes, "maskbased")


@app.function(
    image=maskbased_image,
    gpu="A10G",
    timeout=900,
    volumes={WEIGHTS_DIR: weights_volume},
)
def run_still_maskbased_a10g(person_bytes: bytes, garment_bytes: bytes) -> tuple[bytes, dict]:
    return _run_one(person_bytes, garment_bytes, "maskbased")


# Task 7b: settle the GPU choice on cost AND latency, not latency alone.
# A10G was chosen in task 1 on latency with the still/A10G vs L4 cost coming
# out roughly a wash -- but neither number was checked against the $30/month
# free tier at 150 jobs/day. T4 has 16GB vs the measured 3.65GiB peak VRAM
# (comfortable headroom) and is the cheapest Modal GPU at $0.000150/s, so it's
# worth a real measurement before ruling it out on "probably too slow".
@app.function(
    image=maskbased_image,
    gpu="T4",
    timeout=900,
    volumes={WEIGHTS_DIR: weights_volume},
)
def run_still_maskbased_t4(person_bytes: bytes, garment_bytes: bytes) -> tuple[bytes, dict]:
    return _run_one(person_bytes, garment_bytes, "maskbased")


@app.local_entrypoint()
def maskbased_a10g_check():
    """Mask-based (the shipping path, per decision 2) on A10G -- settles
    decision 1 (GPU choice) with a real mask-based number instead of
    extrapolating from the mask-free matrix."""
    person_bytes = (FIXTURES_DIR / "person_men_yifeng.png").read_bytes()
    garment_bytes = (FIXTURES_DIR / "garment_upper_21514384.jpg").read_bytes()
    OUT_DIR.mkdir(exist_ok=True)
    image_bytes, timings = run_still_maskbased_a10g.remote(person_bytes, garment_bytes)
    (OUT_DIR / "maskbased_a10g.png").write_bytes(image_bytes)
    print(json.dumps(timings))


@app.local_entrypoint()
def maskbased_t4_check():
    """Task 7b: mask-based still on T4 -- re-decides the GPU choice on cost
    AND latency against the $30/month free tier at 150 jobs/day, not latency
    alone (task 1's basis for picking A10G)."""
    person_bytes = (FIXTURES_DIR / "person_men_yifeng.png").read_bytes()
    garment_bytes = (FIXTURES_DIR / "garment_upper_21514384.jpg").read_bytes()
    OUT_DIR.mkdir(exist_ok=True)
    image_bytes, timings = run_still_maskbased_t4.remote(person_bytes, garment_bytes)
    (OUT_DIR / "maskbased_t4.png").write_bytes(image_bytes)
    print(json.dumps(timings))


# ---------------------------------------------------------------------------
# CatV2TON — seconds per second-of-clip
# ---------------------------------------------------------------------------

def _run_video(person_frames: list[bytes], garment_bytes: bytes, variant: str, clip_seconds: float) -> dict:
    """CatV2TON extends CatVTON with overlapping clip-based inference and
    Adaptive Clip Normalization (spec §2.3). We don't vendor that pipeline
    code here sight-unseen; this measures the achievable floor by running
    the still pipeline per-frame (CatV2TON's own per-frame cost is this or
    higher once temporal-consistency overhead is added), which is enough to
    sanity-check the §7.4 cost projection even if it understates true
    CatV2TON latency."""
    import torch

    torch.cuda.reset_peak_memory_stats()

    timings: dict = {"frames": len(person_frames)}
    t0 = time.perf_counter()
    pipeline = _load_pipeline(variant)
    timings["model_load_s"] = time.perf_counter() - t0

    from PIL import Image

    garment = Image.open(io.BytesIO(garment_bytes)).convert("RGB")
    t1 = time.perf_counter()
    for frame_bytes in person_frames:
        person = Image.open(io.BytesIO(frame_bytes)).convert("RGB")
        kwargs = dict(image=person, condition_image=garment, num_inference_steps=50, height=1024, width=768)
        if variant != "maskfree":
            kwargs["mask"] = _auto_mask(person)
        pipeline(**kwargs)
    torch.cuda.synchronize()
    total_s = time.perf_counter() - t1
    timings["generate_s"] = total_s
    timings["seconds_per_clip_second"] = total_s / clip_seconds
    timings["peak_vram_bytes"] = torch.cuda.max_memory_allocated()
    return timings


_video_fns: dict[str, modal.Function] = {}
for _gpu in GPUS:
    def _make_video_fn(gpu=_gpu):
        def _run_video_impl(person_frames, garment_bytes, variant, clip_seconds):
            return _run_video(person_frames, garment_bytes, variant, clip_seconds)

        return app.function(
            image=maskfree_image,  # see run_still: detectron2 build isolated
            gpu=gpu,
            timeout=600,
            volumes={WEIGHTS_DIR: weights_volume},
            serialized=True,  # built in a loop, not module-global
            name=f"run_video_{gpu}",
        )(_run_video_impl)

    _video_fns[_gpu] = _make_video_fn()


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def smoke():
    """Cheapest possible real signal: one still, L4, maskfree, no snapshot.
    Run this before `measure` to confirm the pipeline actually produces a
    try-on image before spending on the full matrix."""
    person_bytes = (FIXTURES_DIR / "person_men_yifeng.png").read_bytes()
    garment_bytes = (FIXTURES_DIR / "garment_upper_21514384.jpg").read_bytes()
    OUT_DIR.mkdir(exist_ok=True)
    image_bytes, timings = run_still.remote(person_bytes, garment_bytes, "maskfree")
    (OUT_DIR / "smoke_maskfree.png").write_bytes(image_bytes)
    print(json.dumps(timings))


@app.local_entrypoint()
def ethnic_check():
    """Spec §11: try knee-length kurta garments onto a neutral base person.
    Looks for the LiveMirror-predicted failure: a knee-length garment
    rendered as a torso-length top or a dress over bare legs.

    Uses run_still_maskbased (mask-based CatVTONPipeline + real SCHP/
    DensePose AutoMasker), NOT run_still (mask-free). During this benchmark
    the mask-free path (CatVTONPix2PixPipeline) was found to produce a flat,
    featureless gray patch for every input regardless of garment or person
    -- confirmed non-functional in our environment (see benchmark doc and
    bench/out/compare_maskfree.png). The mask-based path produces real,
    good-quality try-on renders (bench/out/compare_maskbased.png), so it's
    the only path that can actually answer this question right now.

    Primary fixture: garment_kurta_cream_gold_user_crop.jpg -- the project
    user-supplied cream/gold embroidered kurta, shot flat-lay on a bed. This is
    the real §11 reference garment (full garment in frame: collar, placket,
    sleeves, gold-bordered knee-length hem), replacing the rembg-segmented
    on-model cutouts as the primary case. Those rembg cutouts (from
    person_women_kurti_*.jpg etc, see ATTRIBUTION.md) are kept as a secondary
    comparison set since they're already paid for."""
    base_person = (FIXTURES_DIR / "person_men_yifeng.png").read_bytes()
    OUT_DIR.mkdir(exist_ok=True)

    primary = [
        "garment_kurta_cream_gold_user_crop.jpg",  # user-supplied real flat-lay kurta
        "garment_kurta_cream_gold_user.jpg",  # uncropped, for comparison
    ]
    for name in primary:
        path = FIXTURES_DIR / name
        if not path.exists():
            continue
        image_bytes, timings = run_still_maskbased.remote(base_person, path.read_bytes())
        out_path = OUT_DIR / f"ethnic_{path.stem}.png"
        out_path.write_bytes(image_bytes)
        print(name, json.dumps(timings))

    # Secondary: rembg-segmented on-model cutouts (ATTRIBUTION.md)
    garments = sorted(FIXTURES_DIR.glob("garment_kurta_*.png"))
    for g in garments:
        image_bytes, timings = run_still_maskbased.remote(base_person, g.read_bytes())
        out_path = OUT_DIR / f"ethnic_{g.stem}.png"
        out_path.write_bytes(image_bytes)
        print(g.name, json.dumps(timings))


@app.local_entrypoint()
def measure():
    """Runs the §14 matrix, mask-free only (decision 2 is settled separately
    by compare_mask_variants, which is the only place the detectron2 image
    gets built/billed at all). One still per (gpu, snapshot) and one ~3s
    synthetic clip per gpu."""
    person_bytes = (FIXTURES_DIR / "person_men_yifeng.png").read_bytes()
    garment_bytes = (FIXTURES_DIR / "garment_upper_21514384.jpg").read_bytes()

    OUT_DIR.mkdir(exist_ok=True)
    results: dict = {"stills": [], "video": []}

    for (gpu, snapshot), fn in _still_fns.items():
        image_bytes, timings = fn.remote(person_bytes, garment_bytes, "maskfree")
        timings.update(gpu=gpu, snapshot=snapshot, variant="maskfree")
        results["stills"].append(timings)
        out_path = OUT_DIR / f"still_{gpu}_maskfree_snapshot{snapshot}.png"
        out_path.write_bytes(image_bytes)
        print(json.dumps(timings))

    # ~3s synthetic clip: holds the still fixture across frames (see
    # bench/fixtures/README.md on why no real video fixture is used).
    clip_seconds = 3.0
    fps = 4  # kept low deliberately to bound GPU spend during benchmarking;
    # seconds-per-clip-second is a per-frame rate so this doesn't bias the
    # measured ratio, only the wall-clock cost of measuring it
    frames = [person_bytes] * int(clip_seconds * fps)
    for gpu, fn in _video_fns.items():
        timings = fn.remote(frames, garment_bytes, "maskfree", clip_seconds)
        timings.update(gpu=gpu, variant="maskfree")
        results["video"].append(timings)
        print(json.dumps(timings))

    (OUT_DIR / "measure_results.json").write_text(json.dumps(results, indent=2))


@app.local_entrypoint()
def compare_mask_variants():
    """Decision 2: mask-free vs mask-based on the same inputs, L4 only. The
    only entrypoint that builds/bills the detectron2 image -- everything
    else in this module stays on maskfree_image."""
    person_bytes = (FIXTURES_DIR / "person_men_yifeng.png").read_bytes()
    garment_bytes = (FIXTURES_DIR / "garment_upper_21514384.jpg").read_bytes()
    OUT_DIR.mkdir(exist_ok=True)

    image_bytes, timings = run_still.remote(person_bytes, garment_bytes, "maskfree")
    (OUT_DIR / "compare_maskfree.png").write_bytes(image_bytes)
    print("maskfree", json.dumps(timings))

    image_bytes, timings = run_still_maskbased.remote(person_bytes, garment_bytes)
    (OUT_DIR / "compare_maskbased.png").write_bytes(image_bytes)
    print("maskbased", json.dumps(timings))


@app.local_entrypoint()
def diag_garment_sensitivity():
    """Diagnostic: run the same person against two different garments. If
    garment conditioning is actually reaching the model, outputs should
    differ meaningfully (different colors/patterns). If both collapse to
    the same flat patch, conditioning isn't reaching the UNet at all."""
    person_bytes = (FIXTURES_DIR / "person_men_yifeng.png").read_bytes()
    OUT_DIR.mkdir(exist_ok=True)
    for name in ("garment_upper_21514384.jpg", "garment_overall_21744571.jpg"):
        garment_bytes = (FIXTURES_DIR / name).read_bytes()
        image_bytes, timings = run_still.remote(person_bytes, garment_bytes, "maskfree")
        (OUT_DIR / f"diag_{name}.png").write_bytes(image_bytes)
        print(name, json.dumps(timings))
