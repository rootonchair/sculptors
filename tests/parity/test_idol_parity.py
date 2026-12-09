"""IDOL against fixtures written by the original code (tests/parity/make_idol_fixtures.py).

Run with ``pytest -m parity`` on the GPU the fixtures were made on. Skipped when the fixtures or the weights are not
on this machine. Each stage is fed the original's output of the stage before; the pipeline runs in the original's
precisions. The full sampling runs on one input and its first steps on all.

The original compiles its transformer on CUDA; compiled kernels round differently from eager ones. The fixtures
hold both: the transformer and the sampling are compared to the bit with the original's eager model under the
compiled run's settings, and within the original's own spread with the compiled run.

Measured on 5 inputs on an RTX PRO 6000: the DINOv3 and VAE tokens (the posterior drawn with a CUDA generator), one
transformer call, the first steps and the whole sampling, the octree logits, the anchors (the same random state),
the Gaussian decoder and the activations equal the original's eager model to the bit. Against the compiled run:
3.6e-3 for one call, 8e-5 after 3 steps, 1.6e-2 at the end, which is where the original's own eager model lies
(1.6e-2; off CUDA it lies at 8.7e-3). BiRefNet in float16 rounds differently from torchvision's deformable
convolution: 0.2% of the mask pixels differ by more than one level; given the original's mask the preprocessed image
is the original's. The suite runs in 40 seconds.
"""

import json
import os

import pytest
import torch
from safetensors.torch import load_file

import sculptors as sc

pytestmark = pytest.mark.parity
FIXTURES = os.path.expanduser(os.environ.get("SCULPTORS_IDOL_PARITY_DIR", "~/.cache/sculptors/parity/idol"))
PIPELINE = os.environ.get("SCULPTORS_IDOL_PIPELINE", "sculptors-community/IDOL")
REFERENCE = os.path.expanduser(os.environ.get("SCULPTORS_IDOL_REFERENCE", "~/workspace/3d_refs/idol-sdk"))
EXTRA_IMAGE = os.environ.get("SCULPTORS_IDOL_EXTRA_IMAGE")  # the RGBA image of the last case
FULL = os.environ.get("SCULPTORS_IDOL_PARITY_FULL") == "1"
CASES = range(5)
FULL_SAMPLING_CASES = (0,)
TOL = dict(mask_pixels=5e-3, exact=1e-6, call_compiled=5e-3, early_compiled=2e-4, final_compiled=3e-2)


def rel(a, b) -> float:
    a, b = torch.as_tensor(a).cpu().double(), torch.as_tensor(b).cpu().double()
    return float((a - b).norm() / b.norm())


@pytest.fixture(scope="module")
def meta():
    path = os.path.join(FIXTURES, "meta.json")
    if not os.path.isfile(path):
        pytest.skip(f"no fixtures in {FIXTURES}")
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def pipe():
    try:
        pipe = sc.Pipeline.from_pretrained(PIPELINE)  # "auto": the original's precisions
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"IDOL weights not available: {e}")
    pipe.set_progress_bar_config(disable=True)
    return pipe.to("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module", params=CASES)
def case(request, meta):
    if request.param >= len(meta):
        pytest.skip("no such case in the fixtures")
    return request.param, meta[request.param], load_file(os.path.join(FIXTURES, f"case_{request.param}.safetensors"))


def _image(info):
    import PIL.Image

    path = os.path.join(REFERENCE, info["image"])
    if not os.path.isfile(path) and EXTRA_IMAGE:
        path = EXTRA_IMAGE
    return PIL.Image.open(path)


def _generator_after_noise(pipe, seed):
    """A CUDA generator in the state the original's global one has after the posterior and the starting noise."""
    g = torch.Generator("cuda").manual_seed(seed)
    torch.randn((1, 32, 128, 128), generator=g, device="cuda", dtype=torch.bfloat16)
    torch.randn((1, *pipe.transformer.latent_shape), generator=g, device="cuda")
    torch.randn((1, 1, 5), generator=g, device="cuda")
    return g


def test_preprocessing(pipe, case):
    """The mask from our BiRefNet, then the processor given the original's mask (exact: the same PIL steps)."""
    import numpy as np
    import PIL.Image

    _, info, ref = case
    image = _image(info)
    resized = pipe.image_processor.resize(image)
    mask = None
    if info["has_mask"]:
        ours = torch.from_numpy(np.array(pipe.remove_background([resized])[0]))
        assert (ours.int() - ref["mask"].int()).abs().gt(1).float().mean() < TOL["mask_pixels"]
        mask = PIL.Image.fromarray(ref["mask"].numpy(), "L")
    pixels = pipe.image_processor(images=[resized], masks=[mask]).images[0]
    assert torch.equal((pixels * 255).round().to(torch.uint8), ref["pixels"])


@torch.no_grad()
def test_image_tokens(pipe, case):
    _, info, ref = case
    pixels = ref["pixels"].float().div(255.0)[None]
    tokens, vae_tokens = pipe._encode_pixels(pixels, torch.Generator("cuda").manual_seed(info["seed"]))
    assert rel(tokens, ref["dino_tokens"]) < TOL["exact"]
    mean = pipe.vae.encode(pixels.to(pipe.device, pipe.vae.dtype) * 2 - 1, sample=False).latents
    assert rel(mean.float(), ref["vae_mean"].float()) < TOL["exact"]
    assert rel(vae_tokens, ref["vae_tokens"]) < TOL["exact"]  # the same posterior draw: a CUDA generator is the original's


@torch.no_grad()
def test_transformer_call(pipe, case):
    _, _, ref = case
    dev = pipe.device
    image_tokens = torch.cat([ref["dino_tokens"], torch.zeros_like(ref["dino_tokens"])]).to(dev)
    vae_tokens = torch.cat([ref["vae_tokens"], torch.zeros_like(ref["vae_tokens"])]).to(dev)
    x, cam = torch.cat([ref["noise"]] * 2).to(dev), torch.cat([ref["camera_noise"]] * 2).to(dev)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True  # the sampling settings
    try:
        v, v_cam = pipe.transformer(x, cam, torch.full((2,), 600.0, device=dev), image_tokens, vae_tokens, return_dict=False)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    assert rel(v, ref["velocity_eager"]) < TOL["exact"] and rel(v_cam, ref["camera_velocity_eager"]) < TOL["exact"]
    assert rel(v, ref["velocity"]) < TOL["call_compiled"] and rel(v_cam, ref["camera_velocity"]) < TOL["call_compiled"]


class _Enough(Exception):
    pass


def test_sampling(pipe, case, monkeypatch):
    """From the original's image tokens and noise: the latents after 3 steps, and at the end on one input. The
    original's own spread (eager against its default) is the scale of the final difference."""
    index, info, ref = case
    whole = FULL or index in FULL_SAMPLING_CASES
    monkeypatch.setattr(pipe, "preprocess", lambda image, crop_scale=None: ref["pixels"].float().div(255.0)[None])
    monkeypatch.setattr(pipe, "_encode_pixels", lambda pixels, generator=None: (ref["dino_tokens"].to(pipe.device),
                                                                               ref["vae_tokens"].to(pipe.device)))
    early = {}

    def grab(p, stage, i, t, kw):
        if i == 2:
            early["x"], early["cam"] = kw["latents"].clone(), kw["camera_latents"].clone()
            if not whole:
                raise _Enough

    try:
        out = pipe(None, num_inference_steps=info["steps"], latents=ref["noise"], camera_latents=ref["camera_noise"],
                   output_type="latent", callback_on_step_end=grab)
    except _Enough:
        out = None
    assert rel(early["x"], ref["latents_early_eager"]) < TOL["exact"] and rel(early["cam"], ref["camera_early_eager"]) < TOL["exact"]
    assert rel(early["x"], ref["latents_early"]) < TOL["early_compiled"]
    if out is not None:
        assert rel(out.latents, ref["latents_eager"]) < TOL["exact"]
        spread = rel(ref["latents_offcuda"], ref["latents"])
        print(f"final against the compiled run {rel(out.latents, ref['latents']):.2e}; the original off CUDA against it {spread:.2e}")
        assert rel(out.latents, ref["latents"]) < TOL["final_compiled"]


@torch.no_grad()
def test_decoders(pipe, case):
    """The octree logits at fixed points, the anchors drawn with the original's random state, and the Gaussians of
    the original's anchors."""
    _, info, ref = case
    dev = pipe.device
    latents = ref["latents"].to(dev)
    points = ref["octree_points"][None].to(dev)
    logits = torch.cat([pipe.octree_decoder(points, torch.tensor([r], device=dev), latents).sample for r in (4, 256)])
    assert rel(logits, ref["octree_logits"]) < TOL["exact"]
    anchors = pipe.octree_decoder.sample(latents, info["num_gaussians"] // 32, 8, _generator_after_noise(pipe, info["seed"]))
    assert torch.equal(anchors.cpu(), ref["anchors"])  # the same draws from the same random state
    features = pipe.gaussian_decoder(ref["anchors"].to(dev), latents).sample
    assert rel(features, ref["features"]) < TOL["exact"]
    g = pipe.gaussian_decoder.to_gaussians(ref["anchors"].to(dev), ref["features"].to(dev))[0]
    for name in ("xyz", "features_dc", "scaling", "rotation", "opacity"):
        assert rel(g[name].reshape(-1), ref[f"gaussian_{name}"].reshape(-1)) < TOL["exact"], name
