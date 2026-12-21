"""Model bake-off: do IDM-VTON or Leffa render knee-length garments where
CatVTON refuses to?

Background (do not re-litigate, see docs/superpowers/benchmarks/
2026-12-19-thigh-mask-diagnosis.md and 2026-12-19-geometry-metric.md):
CatVTON renders knee-length Indian kurtas as hip-length tops, and two LoRA
fine-tunes on CatVTON's own weights failed to fix it (`hem_position` moved
1.244 -> 1.265 on a 69-row mask after 5,200 steps). The question here is
whether that truncation is a CatVTON-specific prior or a VTON-family-wide
one, by running the *same* two fixtures through two different out-of-the-box
pipelines with no fine-tuning.

Ported from bench/benchmark.py's working, debugged CatVTON-on-Modal harness
-- same weights volume, same fixtures dir, same "bake weights at image-build
time" pattern, same mistake already avoided (loop-built Modal functions need
explicit unique `name=`, see benchmark.py's own comment on that bug).

Candidates:
- Leffa (franciszzj/Leffa): dual-UNet SD1.5-inpainting based, vendors its
  own humanparsing (ONNX)/openpose/densepose preprocessing in the repo
  itself -- ported here close to the repo's own `app.py` (the Gradio
  Space's `LeffaPredictor`), which is the only runnable reference; the
  packaged `inference.py`/training scripts are not a usable API surface on
  their own.
- IDM-VTON (yisol/IDM-VTON): ~7B param SDXL-based pipeline with hand-patched
  UNet source (`src/unet_hacked_*.py`) and its own vendored preprocessing,
  pinned to an *older*, incompatible dependency stack (diffusers==0.25.0,
  transformers==4.36.2, torch 2.0.1) than Leffa/CatVTON's (diffusers 0.30,
  transformers 4.44, torch 2.4) -- cannot share an image with Leffa, needs
  its own from-scratch build. Per the task's explicit instruction, Leffa
  (smaller, simpler to port) runs first; IDM-VTON is attempted only if
  budget and time remain comfortable margin after Leffa is measured.

Usage:
    modal run bench/bakeoff.py::leffa_bakeoff
    modal run bench/bakeoff.py::idmvton_bakeoff   # only if budget allows
"""

import io
import json
from pathlib import Path

import modal

app = modal.App("vton-bench-bakeoff")

# Same volume CatVTON's benchmark already uses -- HF cache persists across
# builds/runs so a build retry doesn't re-download weights that already
# landed, and different models' snapshot_download calls can coexist under
# different subpaths without fighting over which repo's cache "owns" the
# volume.
weights_volume = modal.Volume.from_name("vton-bench-weights", create_if_missing=True)
WEIGHTS_DIR = "/weights"

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
OUT_DIR = Path(__file__).parent.parent / "out"

PERSON_FIXTURE = "person_women_049713.jpg"  # black leggings -- contrasting
# tone to any cream/gold kurta, per train/geometry_metric.py's own
# documented fix for the SCHP same-tone-merge failure mode. Using the same
# base person CatVTON's 1.244 baseline used keeps hem_position comparable.
# The kurta the measurements in the README were taken on is a photo of a
# privately owned garment and is NOT published in `fixtures/`. The kurta
# entrypoints below therefore need a substitute: drop any knee-length
# cream/gold kurta flat-lay in `fixtures/` and point this at it. The
# comparison only holds if the same file is used for every model in the
# table -- the point of the metric is the difference between models, and a
# different garment silently changes the baseline it is compared against.
KURTA_FIXTURE = "garment_kurta_cream_gold_user_crop.jpg"  # the failing case
WESTERN_FIXTURE = "garment_upper_21514384.jpg"  # cardigan CatVTON renders well


def _require_kurta_fixture() -> None:
    if not (FIXTURES_DIR / KURTA_FIXTURE).exists():
        raise SystemExit(
            f"missing {FIXTURES_DIR / KURTA_FIXTURE}.\n"
            "The kurta used for the published numbers is a privately owned "
            "garment and is not shipped in this repo. Supply your own "
            "knee-length kurta flat-lay and set KURTA_FIXTURE to it; use the "
            "same file for every model you compare."
        )


# ---------------------------------------------------------------------------
# Leffa
# ---------------------------------------------------------------------------

def _bake_leffa_weights():
    """Runs at image-build time, same reasoning as benchmark.py's
    `_bake_weights`: a baked layer beats a first-request download. Only
    pulls the VITON-HD path's files (`allow_patterns`) -- the repo also
    ships a 20.9GB pose_transfer.pth and a second 7.21GB dress_code
    checkpoint, neither needed for this virtual-try-on-only bake-off, and
    downloading them would blow the $6 budget on bandwidth alone."""
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="franciszzj/Leffa",
        local_dir=f"{WEIGHTS_DIR}/leffa_ckpts",
        allow_patterns=[
            "stable-diffusion-inpainting/*",
            "densepose/*",
            "schp/*",
            "humanparsing/*",
            "openpose/*",
            "virtual_tryon.pth",
        ],
    )


leffa_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.4.0",
        "torchvision==0.19.0",
        "torchaudio==2.4.0",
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
        "onnxruntime",
        "einops",
        "scipy",
        "timm",
        # preprocess/openpose/annotator/openpose/util.py imports matplotlib
        # for its contour visualizer -- not in CatVTON's dependency list
        # because CatVTON doesn't vendor OpenPose at all.
        "matplotlib",
    )
    .pip_install("fvcore", "cloudpickle", "omegaconf", "pycocotools")
    .run_commands(
        # Base detectron2 -- same install line that already worked for
        # CatVTON's mask-based image (bench/benchmark.py's maskbased_image).
        "python -m pip install --no-build-isolation --no-deps "
        "git+https://github.com/facebookresearch/detectron2.git",
        # Leffa's DensePosePredictor imports the `densepose` package
        # directly (`from densepose import add_densepose_config`) -- this
        # is detectron2's separate `projects/DensePose` subpackage, NOT
        # included by the base pip install above. CatVTON avoided this by
        # vendoring its own lighter DensePose wrapper
        # (model/DensePose.py); Leffa's own repo does not, so this extra
        # install is required here and was not needed for CatVTON.
        "git clone --depth 1 https://github.com/facebookresearch/detectron2.git /root/detectron2_full",
        "python -m pip install --no-build-isolation --no-deps "
        "-e /root/detectron2_full/projects/DensePose",
        # Leffa's own repo -- vendors leffa/, leffa_utils/, preprocess/
        # (humanparsing ONNX wrapper + openpose torch wrapper), used as a
        # local PYTHONPATH import, same pattern as CatVTON's cloned Space.
        "git clone --depth 1 https://github.com/franciszzj/Leffa /root/leffa_repo",
    )
    .env({"PYTHONPATH": "/root/leffa_repo", "HF_HOME": f"{WEIGHTS_DIR}/hf"})
    .run_function(_bake_leffa_weights, volumes={WEIGHTS_DIR: weights_volume})
)


def _run_leffa(person_bytes: bytes, garment_bytes: bytes, vt_garment_type: str) -> bytes:
    """Ports `LeffaPredictor.leffa_predict`'s virtual_tryon/viton_hd path
    from the Leffa Space's own app.py as closely as possible -- same
    resize_and_center call, same mask/densepose construction order, same
    inference kwargs (ref_acceleration=False, step=30 per the repo's own
    quoted "6 seconds on A100" fp16 default range, scale=2.5, seed=42,
    repaint=False). `vt_garment_type` is the one deliberate deviation from
    app.py's hardcoded default: "dresses" for the knee-length kurta (so the
    *mask* doesn't itself truncate the garment region before the model even
    runs -- the whole point of this test is whether the model's own prior
    truncates it, not whether the mask does) and "upper_body" for the
    Western cardigan control, matching what each garment actually is."""
    import numpy as np
    import torch
    from PIL import Image

    from leffa.inference import LeffaInference
    from leffa.model import LeffaModel
    from leffa.transform import LeffaTransform
    from leffa_utils.densepose_predictor import DensePosePredictor
    from leffa_utils.utils import get_agnostic_mask_hd, resize_and_center
    from preprocess.humanparsing.run_parsing import Parsing
    from preprocess.openpose.run_openpose import OpenPose

    ckpts = f"{WEIGHTS_DIR}/leffa_ckpts"

    parsing = Parsing(
        atr_path=f"{ckpts}/humanparsing/parsing_atr.onnx",
        lip_path=f"{ckpts}/humanparsing/parsing_lip.onnx",
    )
    openpose = OpenPose(body_model_path=f"{ckpts}/openpose/body_pose_model.pth")
    densepose_predictor = DensePosePredictor(
        config_path=f"{ckpts}/densepose/densepose_rcnn_R_50_FPN_s1x.yaml",
        weights_path=f"{ckpts}/densepose/model_final_162be9.pkl",
    )
    model = LeffaModel(
        pretrained_model_name_or_path=f"{ckpts}/stable-diffusion-inpainting",
        pretrained_model=f"{ckpts}/virtual_tryon.pth",
        dtype="float16",
    )
    inference = LeffaInference(model=model)

    person = Image.open(io.BytesIO(person_bytes)).convert("RGB")
    garment = Image.open(io.BytesIO(garment_bytes)).convert("RGB")

    src_image = resize_and_center(person, 768, 1024)
    ref_image = resize_and_center(garment, 768, 1024)
    src_arr = np.array(src_image)

    model_parse, _ = parsing(src_image.resize((384, 512)))
    keypoints = openpose(src_image.resize((384, 512)))
    mask = get_agnostic_mask_hd(model_parse, keypoints, vt_garment_type)
    mask = mask.resize((768, 1024))

    seg = densepose_predictor.predict_seg(src_arr)[:, :, ::-1]
    densepose = Image.fromarray(seg)

    transform = LeffaTransform()
    data = {
        "src_image": [src_image],
        "ref_image": [ref_image],
        "mask": [mask],
        "densepose": [densepose],
    }
    data = transform(data)
    output = inference(
        data,
        ref_acceleration=False,
        num_inference_steps=30,
        guidance_scale=2.5,
        seed=42,
        repaint=False,
    )
    gen_image = output["generated_image"][0]

    buf = io.BytesIO()
    gen_image.save(buf, format="PNG")
    return buf.getvalue()


@app.function(
    image=leffa_image,
    gpu="A10G",
    timeout=1200,
    volumes={WEIGHTS_DIR: weights_volume},
)
def run_leffa(person_bytes: bytes, garment_bytes: bytes, vt_garment_type: str) -> bytes:
    return _run_leffa(person_bytes, garment_bytes, vt_garment_type)


@app.local_entrypoint()
def leffa_bakeoff():
    """Runs Leffa on both fixtures (kurta with vt_garment_type="dresses",
    Western cardigan with "upper_body") in one container lifetime -- one
    cold start, matching benchmark.py's own cost-control pattern of batching
    calls into a single container where possible. Saves renders under
    train/out/ with names the bake-off doc's geometry_metric pass expects."""
    OUT_DIR.mkdir(exist_ok=True)
    train_out = OUT_DIR

    person_bytes = (FIXTURES_DIR / PERSON_FIXTURE).read_bytes()

    _require_kurta_fixture()
    kurta_bytes = (FIXTURES_DIR / KURTA_FIXTURE).read_bytes()
    image_bytes = run_leffa.remote(person_bytes, kurta_bytes, "dresses")
    out_path = train_out / "bakeoff_leffa_kurta.png"
    out_path.write_bytes(image_bytes)
    print(f"wrote {out_path}")

    western_bytes = (FIXTURES_DIR / WESTERN_FIXTURE).read_bytes()
    image_bytes = run_leffa.remote(person_bytes, western_bytes, "upper_body")
    out_path = train_out / "bakeoff_leffa_cardigan.png"
    out_path.write_bytes(image_bytes)
    print(f"wrote {out_path}")


@app.local_entrypoint()
def leffa_control():
    """Mask-obedience control.

    The main `leffa_bakeoff` run gave the kurta a "dresses" mask and Leffa
    filled it to row 863 (hem_position 3.13, past the knee). That alone
    does not separate two explanations:

      (a) Leffa follows whatever mask it is given, so the hip clamp is a
          CatVTON property and the length is a *mask* parameter; or
      (b) Leffa over-extends any garment regardless of mask extent.

    Running the same kurta through the "upper_body" mask -- the exact mask
    family CatVTON was given when it scored 1.244 -- separates them. Under
    (a) the hem lands near the hip; under (b) it stays near the ankle.
    One container, one fixture, ~1 GPU-minute."""
    OUT_DIR.mkdir(exist_ok=True)
    train_out = OUT_DIR

    person_bytes = (FIXTURES_DIR / PERSON_FIXTURE).read_bytes()
    _require_kurta_fixture()
    kurta_bytes = (FIXTURES_DIR / KURTA_FIXTURE).read_bytes()

    image_bytes = run_leffa.remote(person_bytes, kurta_bytes, "upper_body")
    out_path = train_out / "bakeoff_leffa_kurta_upperbody.png"
    out_path.write_bytes(image_bytes)
    print(f"wrote {out_path}")


# ---------------------------------------------------------------------------
# IDM-VTON -- only attempted if Leffa's build/run comes in well under
# budget. Separate image: pinned to IDM-VTON's own (older) dependency
# stack, which cannot share leffa_image's torch/diffusers/transformers
# pins. See module docstring.
# ---------------------------------------------------------------------------

def _bake_idmvton_weights():
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id="yisol/IDM-VTON", local_dir=f"{WEIGHTS_DIR}/idmvton_ckpts")


idmvton_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.0.1",
        "torchvision==0.15.2",
        "torchaudio==2.0.2",
        "accelerate==0.25.0",
        "transformers==4.36.2",
        "diffusers==0.25.0",
        "einops==0.7.0",
        "bitsandbytes==0.39.0",
        "scipy==1.11.1",
        "opencv-python-headless",
        # NOT pinned to the repo's own 1.16.2: that wheel's .so has an
        # executable-stack flag Modal's container glibc rejects
        # ("cannot enable executable stack as shared object requires:
        # Invalid argument") -- a packaging-era binary-compat issue, not a
        # version-compatibility one. A current build (same unpinned choice
        # already made for Leffa's onnxruntime dependency) loads fine and
        # the ONNX parsing models themselves are unaffected by the
        # runtime's version.
        "onnxruntime",
        "huggingface_hub==0.24.5",
        "pillow",
        "numpy<2",
        # gradio_demo/densepose/data/video/video_keyframe_dataset.py imports
        # av at module load time (just to register a video dataset this
        # bake-off never uses) -- same class of vendored-dependency gap as
        # Leffa's matplotlib miss, not in environment.yaml's own pinned list.
        "av",
        # preprocess/openpose/annotator/openpose/util.py imports matplotlib
        # -- same gap Leffa's identical vendored OpenPose code had (both
        # repos share this preprocessing code; neither's own requirements
        # list it).
        "matplotlib",
        # preprocess/openpose/annotator/openpose/hand.py imports
        # skimage.measure.label -- same vendored-dependency-gap pattern.
        "scikit-image",
    )
    .pip_install("fvcore", "cloudpickle", "omegaconf", "pycocotools")
    .run_commands(
        "python -m pip install --no-build-isolation --no-deps "
        "git+https://github.com/facebookresearch/detectron2.git",
        "git clone --depth 1 https://github.com/facebookresearch/detectron2.git /root/detectron2_full",
        "python -m pip install --no-build-isolation --no-deps "
        "-e /root/detectron2_full/projects/DensePose",
        "git clone --depth 1 https://github.com/yisol/IDM-VTON /root/idmvton_repo",
        "pip install -r /root/idmvton_repo/gradio_demo/requirements.txt || true",
    )
    .env({"PYTHONPATH": "/root/idmvton_repo:/root/idmvton_repo/gradio_demo", "HF_HOME": f"{WEIGHTS_DIR}/hf"})
    .run_function(_bake_idmvton_weights, volumes={WEIGHTS_DIR: weights_volume})
)


def _run_idmvton(person_bytes: bytes, garment_bytes: bytes, garment_des: str) -> bytes:
    """Ports `gradio_demo/app.py::start_tryon`'s auto-mask path as closely
    as possible. `is_checked_crop=False` (use the fixture at its own aspect
    ratio, matching how Leffa/CatVTON were run here)."""
    import sys

    sys.path.insert(0, "/root/idmvton_repo")
    sys.path.insert(0, "/root/idmvton_repo/gradio_demo")

    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms.functional import to_pil_image
    from transformers import (
        AutoTokenizer,
        CLIPImageProcessor,
        CLIPTextModel,
        CLIPTextModelWithProjection,
        CLIPVisionModelWithProjection,
    )
    from diffusers import AutoencoderKL, DDPMScheduler
    from detectron2.data.detection_utils import _apply_exif_orientation, convert_PIL_to_numpy

    base_path = f"{WEIGHTS_DIR}/idmvton_ckpts"
    device = "cuda"

    from src.tryon_pipeline import StableDiffusionXLInpaintPipeline as TryonPipeline
    from src.unet_hacked_garmnet import UNet2DConditionModel as UNet2DConditionModel_ref
    from src.unet_hacked_tryon import UNet2DConditionModel
    from utils_mask import get_mask_location
    import apply_net
    from preprocess.humanparsing.run_parsing import Parsing
    from preprocess.openpose.run_openpose import OpenPose

    unet = UNet2DConditionModel.from_pretrained(base_path, subfolder="unet", torch_dtype=torch.float16)
    tokenizer_one = AutoTokenizer.from_pretrained(base_path, subfolder="tokenizer", use_fast=False)
    tokenizer_two = AutoTokenizer.from_pretrained(base_path, subfolder="tokenizer_2", use_fast=False)
    noise_scheduler = DDPMScheduler.from_pretrained(base_path, subfolder="scheduler")
    text_encoder_one = CLIPTextModel.from_pretrained(base_path, subfolder="text_encoder", torch_dtype=torch.float16)
    text_encoder_two = CLIPTextModelWithProjection.from_pretrained(
        base_path, subfolder="text_encoder_2", torch_dtype=torch.float16
    )
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        base_path, subfolder="image_encoder", torch_dtype=torch.float16
    )
    vae = AutoencoderKL.from_pretrained(base_path, subfolder="vae", torch_dtype=torch.float16)
    unet_encoder = UNet2DConditionModel_ref.from_pretrained(
        base_path, subfolder="unet_encoder", torch_dtype=torch.float16
    )
    parsing_model = Parsing(0)
    openpose_model = OpenPose(0)

    pipe = TryonPipeline.from_pretrained(
        base_path,
        unet=unet,
        vae=vae,
        feature_extractor=CLIPImageProcessor(),
        text_encoder=text_encoder_one,
        text_encoder_2=text_encoder_two,
        tokenizer=tokenizer_one,
        tokenizer_2=tokenizer_two,
        scheduler=noise_scheduler,
        image_encoder=image_encoder,
        torch_dtype=torch.float16,
    )
    pipe.unet_encoder = unet_encoder
    pipe.to(device)
    pipe.unet_encoder.to(device)
    openpose_model.preprocessor.body_estimation.model.to(device)

    tensor_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])

    human_img = Image.open(io.BytesIO(person_bytes)).convert("RGB").resize((768, 1024))
    garm_img = Image.open(io.BytesIO(garment_bytes)).convert("RGB").resize((768, 1024))

    keypoints = openpose_model(human_img.resize((384, 512)))
    model_parse, _ = parsing_model(human_img.resize((384, 512)))
    mask, _ = get_mask_location("hd", "dresses", model_parse, keypoints)
    mask = mask.resize((768, 1024))

    human_img_arg = _apply_exif_orientation(human_img.resize((384, 512)))
    human_img_arg = convert_PIL_to_numpy(human_img_arg, format="BGR")

    args = apply_net.create_argument_parser().parse_args(
        (
            "show",
            f"{base_path}/densepose/densepose_rcnn_R_50_FPN_s1x.yaml",
            f"{base_path}/densepose/model_final_162be9.pkl",
            "dp_segm",
            "-v",
            "--opts",
            "MODEL.DEVICE",
            "cuda",
        )
    )
    pose_img = args.func(args, human_img_arg)
    pose_img = pose_img[:, :, ::-1]
    pose_img = Image.fromarray(pose_img).resize((768, 1024))

    with torch.no_grad(), torch.cuda.amp.autocast(), torch.inference_mode():
        prompt = "model is wearing " + garment_des
        negative_prompt = "monochrome, lowres, bad anatomy, worst quality, low quality"
        (
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
        ) = pipe.encode_prompt(
            prompt, num_images_per_prompt=1, do_classifier_free_guidance=True, negative_prompt=negative_prompt
        )
        prompt_c = "a photo of " + garment_des
        (prompt_embeds_c, _, _, _) = pipe.encode_prompt(
            [prompt_c], num_images_per_prompt=1, do_classifier_free_guidance=False, negative_prompt=[negative_prompt]
        )

        pose_tensor = tensor_transform(pose_img).unsqueeze(0).to(device, torch.float16)
        garm_tensor = tensor_transform(garm_img).unsqueeze(0).to(device, torch.float16)
        generator = torch.Generator(device).manual_seed(42)
        images = pipe(
            prompt_embeds=prompt_embeds.to(device, torch.float16),
            negative_prompt_embeds=negative_prompt_embeds.to(device, torch.float16),
            pooled_prompt_embeds=pooled_prompt_embeds.to(device, torch.float16),
            negative_pooled_prompt_embeds=negative_pooled_prompt_embeds.to(device, torch.float16),
            num_inference_steps=30,
            generator=generator,
            strength=1.0,
            pose_img=pose_tensor.to(device, torch.float16),
            text_embeds_cloth=prompt_embeds_c.to(device, torch.float16),
            cloth=garm_tensor.to(device, torch.float16),
            mask_image=mask,
            image=human_img,
            height=1024,
            width=768,
            ip_adapter_image=garm_img.resize((768, 1024)),
            guidance_scale=2.0,
        )[0]

    buf = io.BytesIO()
    images[0].save(buf, format="PNG")
    return buf.getvalue()


@app.function(
    image=idmvton_image,
    gpu="A10G",
    timeout=1200,
    volumes={WEIGHTS_DIR: weights_volume},
)
def run_idmvton(person_bytes: bytes, garment_bytes: bytes, garment_des: str) -> bytes:
    return _run_idmvton(person_bytes, garment_bytes, garment_des)


@app.local_entrypoint()
def idmvton_bakeoff():
    """Only run this after checking `modal billing summary` against
    Leffa's actual cost -- the task brief caps the whole bake-off at $6 and
    says to report IDM-VTON untested rather than overrun, not to fight a
    7B-param SDXL build to the end no matter the cost."""
    OUT_DIR.mkdir(exist_ok=True)
    train_out = OUT_DIR

    person_bytes = (FIXTURES_DIR / PERSON_FIXTURE).read_bytes()

    _require_kurta_fixture()
    kurta_bytes = (FIXTURES_DIR / KURTA_FIXTURE).read_bytes()
    image_bytes = run_idmvton.remote(person_bytes, kurta_bytes, "a cream and gold embroidered knee-length kurta")
    out_path = train_out / "bakeoff_idmvton_kurta.png"
    out_path.write_bytes(image_bytes)
    print(f"wrote {out_path}")

    western_bytes = (FIXTURES_DIR / WESTERN_FIXTURE).read_bytes()
    image_bytes = run_idmvton.remote(person_bytes, western_bytes, "a gray cardigan")
    out_path = train_out / "bakeoff_idmvton_cardigan.png"
    out_path.write_bytes(image_bytes)
    print(f"wrote {out_path}")
