"""Hunyuan3D 2.1 (shape) against fixtures written by the original code (tests/parity/make_hunyuan3d_fixtures.py).

Run with ``pytest -m parity`` on the GPU the fixtures were made on. Skipped when the fixtures or the weights are not
on this machine. Each stage is fed the original's output of the stage before; the pipeline runs in the original's
precision (float16). The full sampling runs on one input and its first steps on all; meshes are compared as surfaces
on two inputs (``SCULPTORS_HUNYUAN3D_PARITY_FULL=1``: all of them).

Measured on 5 inputs on an RTX PRO 6000 in float16: the image tokens, one transformer call, the first steps, the
whole sampling and the VAE field equal the original's to the bit (the field: 4e-6 on one input). Preprocessing is
exact with OpenCV installed and up to 2% off without it (PyTorch's resizes). Meshes from our extraction lie on the
original's surface. The suite runs in under 4 minutes.
"""

import json
import os

import pytest
import torch
from safetensors.torch import load_file

import sculptors as sc

pytestmark = pytest.mark.parity
FIXTURES = os.path.expanduser(os.environ.get("SCULPTORS_HUNYUAN3D_PARITY_DIR", "~/.cache/sculptors/parity/hunyuan3d"))
PIPELINE = os.environ.get("SCULPTORS_HUNYUAN3D_PIPELINE", "sculptors-community/Hunyuan3D-2.1")
REFERENCE = os.path.expanduser(os.environ.get("SCULPTORS_HUNYUAN3D_REFERENCE", "~/workspace/3d_refs/Hunyuan3D-2.1"))
FULL = os.environ.get("SCULPTORS_HUNYUAN3D_PARITY_FULL") == "1"
CASES = range(5)
FULL_SAMPLING_CASES, MESH_CASES = (0,), (0, 1)
TOL = dict(image=0.025, tokens=1e-6, call=1e-6, early=1e-6, final=1e-6, logits=1e-4, surface=0.01)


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
        pipe = sc.Pipeline.from_pretrained(PIPELINE)  # "auto": float16, as the original
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Hunyuan3D weights not available: {e}")
    return pipe.to("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module", params=CASES)
def case(request, meta):
    if request.param >= len(meta):
        pytest.skip("no such case in the fixtures")
    return request.param, meta[request.param], load_file(os.path.join(FIXTURES, f"case_{request.param}.safetensors"))


def test_preprocessing(pipe, case):
    """Exact with OpenCV; without it the resizes are PyTorch's and the bound is that difference (2% measured)."""
    import PIL.Image

    _, info, ref = case
    image = PIL.Image.open(os.path.join(REFERENCE, info["image"])).convert("RGBA")
    out = pipe.image_processor(images=[image], return_tensors="pt")
    theirs = (ref["image"].float() + 1) / 2
    assert rel(out.pixel_values, theirs) < TOL["image"]


@torch.no_grad()
def test_image_tokens(pipe, case):
    _, _, ref = case
    pixels = pipe.image_processor.encoder_input(((ref["image"].float() + 1) / 2).to(pipe.device), pipe.image_encoder.dtype)
    tokens = pipe.image_encoder(pixels).last_hidden_state
    assert rel(tokens, ref["cond"]) < TOL["tokens"]


@torch.no_grad()
def test_transformer_call(pipe, case):
    _, _, ref = case
    dev, dtype = pipe.device, pipe.transformer.dtype
    cond = torch.cat([ref["cond"], torch.zeros_like(ref["cond"])]).to(dev, dtype)
    x = torch.cat([ref["noise"]] * 2).to(dev, dtype)
    out = pipe.transformer(x, torch.full((2,), float(ref["timestep"]), device=dev, dtype=dtype), cond).sample
    assert rel(out, ref["velocity"]) < TOL["call"]


class _Enough(Exception):
    pass


def test_sampling(pipe, case, monkeypatch):
    """The original's loop is checked against its own __call__, then ours against it from the same image tokens."""
    index, info, ref = case
    assert rel(ref["latents"], ref["latents_call"]) < 1e-3
    whole = FULL or index in FULL_SAMPLING_CASES
    monkeypatch.setattr(pipe, "encode_image", lambda image: ref["cond"].to(pipe.device))
    early = {}

    def grab(p, stage, i, t, kw):
        if i == 2:
            early["x"] = kw["latents"].clone()
            if not whole:
                raise _Enough

    try:
        latents = pipe(None, num_inference_steps=info["steps"], guidance_scale=info["guidance_scale"], latents=ref["noise"],
                       output_type="latent", callback_on_step_end=grab).latents
    except _Enough:
        latents = None
    assert rel(early["x"], ref["latents_early"]) < TOL["early"]
    if latents is not None:
        assert rel(latents, ref["latents"]) < TOL["final"]


@torch.no_grad()
def test_vae_field(pipe, case):
    _, _, ref = case
    tokens = pipe.vae.decode_latents(ref["latents"].to(pipe.device, pipe.vae.dtype))
    points = ref["points"][:, :50_000]
    logits = pipe.vae.query(tokens, points.to(pipe.device))
    assert rel(logits, ref["logits"][:, :50_000]) < TOL["logits"]


def test_mesh(pipe, case):
    """Our extraction (sampled field, surface nets) against the original's dense marching cubes, as surfaces."""
    from sculptors.pipelines.triflow.geometry import SurfaceIndex

    index, info, ref = case
    if not (FULL or index in MESH_CASES):
        pytest.skip("meshes are compared on two inputs; set SCULPTORS_HUNYUAN3D_PARITY_FULL=1 for all")
    grid = pipe.decode_latents(ref["latents"].to(pipe.device), info["octree_resolution"], info["box_v"])
    mesh = pipe.mesh_processor.postprocess(grid)[0]
    ours, theirs = mesh.vertices.double().numpy(), ref["mesh_vertices"].double().numpy()
    to_theirs = SurfaceIndex(theirs, ref["mesh_faces"].numpy(), spacing=0.01).closest(ours)[2]
    to_ours = SurfaceIndex(ours, mesh.faces.numpy(), spacing=0.01).closest(theirs)[2]
    assert to_theirs.mean() < TOL["surface"] and to_ours.mean() < TOL["surface"]
