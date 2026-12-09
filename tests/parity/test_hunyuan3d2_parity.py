"""Hunyuan3D 2.0 (shape) against fixtures written by the original code (tests/parity/make_hunyuan3d2_fixtures.py).

Run with ``pytest -m parity`` on the GPU the fixtures were made on. Skipped when the fixtures or the weights are not
on this machine. Three variants cover every path of the port: 2mini (classifier-free guidance), 2mini-turbo
(guidance embedding, consistency schedule, 1022-pixel encoder input, its turbo VAE) and 2mv-fast (views). Each stage
is fed the original's output of the stage before, in float16. Meshes are not compared: the extraction is Hunyuan3D
2.1's, compared in its own suite.

Measured on an RTX PRO 6000 in float16, two inputs per variant: every stage equals the original's to the bit, from the
preprocessed images (with OpenCV; up to 2% off without it, as in 2.1) to the field of both VAEs. The suite runs in
40 seconds.
"""

import json
import os

import pytest
import torch
from safetensors.torch import load_file

import sculptors as sc

pytestmark = pytest.mark.parity
FIXTURES = os.path.expanduser(os.environ.get("SCULPTORS_HUNYUAN3D2_PARITY_DIR", "~/.cache/sculptors/parity/hunyuan3d2"))
# a folder with one converted pipeline per variant: mini, mini-turbo, mv-fast, and mini-turbo-vae (2mini-turbo with its turbo VAE)
PIPELINES = os.path.expanduser(os.environ.get("SCULPTORS_HUNYUAN3D2_PIPELINES", "~/.cache/sculptors/hunyuan3d2"))
REFERENCE = os.path.expanduser(os.environ.get("SCULPTORS_HUNYUAN3D2_REFERENCE", "~/workspace/3d_refs/Hunyuan3D-2"))
TOL = dict(image=0.025, tokens=1e-6, call=1e-6, early=1e-6, final=1e-6, logits=1e-6)
_PIPES = {}


def _check(name: str, value: float, key: str = None) -> None:
    """Print the measurement (run with -s to see them), then compare it with its tolerance."""
    print(f"MEASURE {name} {value:.3e}")
    assert value < TOL[key or name], name


def rel(a, b) -> float:
    a, b = torch.as_tensor(a).cpu().double(), torch.as_tensor(b).cpu().double()
    return float((a - b).norm() / b.norm())


def _meta():
    path = os.path.join(FIXTURES, "meta.json")
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return json.load(f)


def _pipe(name):
    if name not in _PIPES:
        for other in list(_PIPES):  # one at a time on the GPU
            del _PIPES[other]
        torch.cuda.empty_cache()
        try:
            pipe = sc.Pipeline.from_pretrained(os.path.join(PIPELINES, name))
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"Hunyuan3D 2.0 weights not available: {e}")
        pipe.set_progress_bar_config(disable=True)
        _PIPES[name] = pipe.to("cuda" if torch.cuda.is_available() else "cpu")
    return _PIPES[name]


CASES = [pytest.param(m, id=f"{m['variant']}-{m['case']}") for m in _meta()] or [pytest.param(None, id="no-fixtures")]


@pytest.fixture(scope="module", params=CASES)  # module scope: pytest groups the tests by case, so a variant loads once
def case(request):
    info = request.param
    if info is None:
        pytest.skip(f"no fixtures in {FIXTURES}")
    return info, load_file(os.path.join(FIXTURES, f"{info['variant']}_{info['case']}.safetensors")), _pipe(info["variant"])


def _images(info):
    import PIL.Image

    item = info["image"]
    if isinstance(item, dict):
        return {k: PIL.Image.open(os.path.join(REFERENCE, p)).convert("RGBA") for k, p in item.items()}
    return PIL.Image.open(os.path.join(REFERENCE, item)).convert("RGBA")


def test_preprocessing(case):
    from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d2 import VIEWS

    info, ref, pipe = case
    images = _images(info)
    if isinstance(images, dict):
        images = [images[v] for v in VIEWS if v in images]
    out = pipe.image_processor(images=images if isinstance(images, list) else [images], return_tensors="pt").images
    theirs = ((ref["image"].float() + 1) / 2).reshape(out.shape)
    _check(info["variant"] + " image", rel(out, theirs), "image")


@torch.no_grad()
def test_image_tokens(case, monkeypatch):
    """From the original's preprocessed images: DINOv2-giant tokens (and, for 2mv, the view embeddings)."""
    info, ref, pipe = case
    pixels = ((ref["image"].float() + 1) / 2).reshape(-1, *ref["image"].shape[-3:])
    proc = pipe.image_processor
    monkeypatch.setattr(proc, "preprocess", lambda images, masks=None, return_tensors="pt", dtype=None, device=None:
                        sc.BatchFeature(pixel_values=proc.encoder_input(pixels.to(device), dtype)))
    monkeypatch.setattr(pipe, "remove_background", lambda images: [None] * len(images))
    tokens = pipe.encode_image(_images(info))
    _check(info["variant"] + " tokens", rel(tokens, ref["cond"]), "tokens")


@torch.no_grad()
def test_transformer_call(case):
    info, ref, pipe = case
    dev, dtype = pipe.device, pipe.transformer.dtype
    cond, noise = ref["cond"].to(dev, dtype), ref["noise"].to(dev, dtype)
    if info["distilled"]:
        x, guidance = noise, torch.tensor([info["guidance_scale"]], device=dev, dtype=dtype)
    else:
        x, cond, guidance = torch.cat([noise] * 2), torch.cat([cond, torch.zeros_like(cond)]), None
    out = pipe.transformer(x, torch.full((x.shape[0],), float(ref["timestep"]), device=dev, dtype=dtype), cond, guidance=guidance).sample
    _check(info["variant"] + " call", rel(out, ref["velocity"]), "call")


def test_sampling(case, monkeypatch):
    info, ref, pipe = case
    assert rel(ref["latents"], ref["latents_call"]) < 1e-3, "the original's loop is its __call__"
    monkeypatch.setattr(pipe, "encode_image", lambda image: ref["cond"].to(pipe.device))
    early = {}

    def keep(p, stage, i, t, kw):  # returns None: a returned dict would replace the latents
        early[i] = kw["latents"].clone()

    out = pipe(None, num_inference_steps=info["steps"], guidance_scale=info["guidance_scale"], latents=ref["noise"], output_type="latent",
               callback_on_step_end=keep)
    _check(info["variant"] + " early", rel(early[2], ref["latents_early"]), "early")
    _check(info["variant"] + " final", rel(out.latents, ref["latents"]), "final")


@torch.no_grad()
def test_vae_field(case):
    info, ref, pipe = case
    vaes = [("logits", pipe.vae)]
    if "logits_turbo_vae" in ref:
        turbo = sc.Hunyuan3DShapeVAE.from_pretrained(os.path.join(PIPELINES, "mini-turbo-vae"), subfolder="vae", dtype="auto")
        vaes.append(("logits_turbo_vae", turbo.to(pipe.device)))
    for key, vae in vaes:
        tokens = vae.decode_latents(ref["latents"].to(pipe.device, vae.dtype))
        logits = vae.query(tokens, ref["points"].to(pipe.device))
        _check(info["variant"] + " " + key, rel(logits, ref[key]), "logits")
