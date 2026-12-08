"""TRELLIS.2 against fixtures written by the original code (tests/parity/make_trellis2_fixtures.py).

Run with ``pytest -m parity``. Skipped when the fixtures or the weights are not on this machine.
The structure stage runs anywhere; the fixtures of the shape and texture stages need the original's
CUDA extensions, so those tests run where such fixtures were written.

Tolerances depend on the device. On an Apple GPU both implementations round alike and agree to 1e-6.
On CUDA (measured on an RTX PRO 6000) one float32 call of a flow model differs from the same call
repeated by about 1%, which is also its distance to the original; the CUDA tolerances are that noise.
In the released precision mix (fixtures written with ``--dtype native``) the same GPU is deterministic:
the flow models and whole samplings equal the original's bit for bit, and the float16 decoders differ
from the original's by their own rounding (see ``DECODER``).
"""

import json
import os

import PIL.Image
import pytest
import torch
from safetensors.torch import load_file, load_model

import sculptors as sc

pytestmark = pytest.mark.parity
FIXTURES = os.path.expanduser(os.environ.get("SCULPTORS_TRELLIS2_PARITY_DIR", "~/.cache/sculptors/parity/trellis2"))
CASES = range(5)
PIPELINE = os.environ.get("SCULPTORS_TRELLIS2_PIPELINE", "sculptors-community/TRELLIS.2-4B")  # a converted pipeline: a Hub id or a folder written by the conversion script
#        one flow call, latents after 3 steps, voxel IoU after a full sampling
TOLERANCES = {"cuda": (5e-2, 2e-2, 0.9), "default": (1e-3, 1e-4, 0.98)}
# Decoders, fed with the original's latent: voxel IoU, relative difference of the values, share of equal edge flags,
# mean vertex difference in voxels, relative difference of the face count. In float16 the two implementations sum
# the convolution in a different order and land as far from each other as either is from float32 (4-9%).
DECODER = {"float32": (0.9999, 1e-2, 0.9999, 1e-3, 1e-4), "native": (0.99, 0.15, 0.99, 1e-2, 1e-3)}


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / b.norm())


@pytest.fixture(scope="module")
def meta():
    path = os.path.join(FIXTURES, "meta.json")
    if not os.path.isfile(path):
        pytest.skip(f"no fixtures in {FIXTURES}")
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def pipe(meta):
    from huggingface_hub import hf_hub_download
    from sculptors.models.transformers.transformer_trellis2 import Trellis2FlowTransformer
    from sculptors.models.autoencoders.autoencoder_trellis2 import Trellis2StructureDecoder
    from sculptors.pipelines.trellis2 import Trellis2ImageProcessor, Trellis2Pipeline

    try:  # the structure stage from the original files, which are small enough for a laptop
        transformers = pytest.importorskip("transformers")
        flow_file = hf_hub_download(meta["repo"], "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors", local_files_only=True)
        decoder_file = hf_hub_download("microsoft/TRELLIS-image-large", "ckpts/ss_dec_conv3d_16l8_fp16.safetensors", local_files_only=True)
        encoder = transformers.DINOv3ViTModel.from_pretrained(meta["image_encoder"], local_files_only=True).eval()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"TRELLIS.2 weights not available locally: {e}")
    flow, decoder = Trellis2FlowTransformer(), Trellis2StructureDecoder()
    load_model(flow, flow_file)
    load_model(decoder, decoder_file)
    if meta.get("dtype") == "native":  # the released mix: bfloat16 flow blocks, float16 decoder blocks
        flow.cast(torch.bfloat16), decoder.cast(torch.float16)
    pipe = Trellis2Pipeline(Trellis2ImageProcessor(), encoder, flow.eval(), decoder.eval(),
                            sc.FlowMatchEulerScheduler(timestep_scale=1000.0))
    return pipe.to(meta["device"])


@pytest.fixture(scope="module")
def tol(meta):
    if meta.get("dtype") == "native":  # half-precision blocks are deterministic and the flow models match to the last bit
        return 1e-6, 1e-6, 0.999
    return TOLERANCES.get(meta["device"].split(":")[0], TOLERANCES["default"])


@pytest.fixture(scope="module")
def dec_tol(meta):
    return DECODER[meta.get("dtype", "float32")]


@pytest.fixture(scope="module", params=CASES)
def case(request):
    return request.param, load_file(os.path.join(FIXTURES, f"structure_{request.param}.safetensors"))


def test_preprocessing(pipe, case):
    i, _ = case
    ours = pipe.image_processor.prepare(PIL.Image.open(os.path.join(FIXTURES, f"input_{i}.png")))
    assert ours.tobytes() == PIL.Image.open(os.path.join(FIXTURES, f"prepared_{i}.png")).tobytes()


def test_image_tokens(pipe, case):
    i, ref = case
    tokens = pipe.encode_image(PIL.Image.open(os.path.join(FIXTURES, f"input_{i}.png")), 512)
    assert rel(tokens, ref["cond_512"]) < 1e-3


@torch.no_grad()
def test_structure_flow_call(pipe, case, meta, tol):
    _, ref = case
    r = pipe.structure_transformer.resolution
    g = torch.arange(r)
    coords = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    out = pipe.structure_transformer(ref["noise"].flatten(2).transpose(1, 2).to(pipe.device), torch.tensor(meta["timestep"]),
                              ref["cond_512"].to(pipe.device), coords).sample
    assert rel(out.transpose(1, 2).reshape(ref["flow_out"].shape), ref["flow_out"]) < tol[0]


@torch.no_grad()
def test_structure_decoder(pipe, case):
    _, ref = case
    logits = pipe.structure_decoder(ref["latents"].to(pipe.device)).sample.cpu()
    assert rel(logits, ref["occupancy_logits"]) < 1e-2
    assert ((logits > 0) == (ref["occupancy_logits"] > 0)).float().mean() > 0.9999


def test_structure_from_image(pipe, case, meta, tol):
    """Image and stored noise in, occupied voxels out: preprocessing, encoder, guidance, scheduler and decoder together."""
    i, ref = case
    early = {}

    def grab(p, stage, step, t, kwargs):
        if step == meta["early_steps"] - 1:
            early["latents"] = kwargs["latents"].clone()

    params = meta["structure_sampler"]
    cond = pipe.encode_image(PIL.Image.open(os.path.join(FIXTURES, f"input_{i}.png")), 512)
    coords, latents = pipe.sample_structure(
        cond, 32, num_inference_steps=params["steps"], guidance_scale=params["guidance_strength"],
        guidance_rescale=params["guidance_rescale"], guidance_interval=params["guidance_interval"], shift=params["rescale_t"],
        latents=ref["noise"], callback_on_step_end=grab)
    assert rel(early["latents"].transpose(1, 2).reshape(ref["latents_early"].shape), ref["latents_early"]) < tol[1]
    ours = {tuple(c) for c in coords.cpu().tolist()}
    theirs = {tuple(c) for c in ref["coords_32"][:, 1:].tolist()}
    assert len(ours & theirs) / len(ours | theirs) > tol[2]


# -- shape and texture stages -----------------------------------------------------
@pytest.fixture(scope="module")
def full(meta):
    if "shape" not in meta["stages"]:
        pytest.skip("the fixtures hold the structure stage only")
    try:
        pipe = sc.Pipeline.from_pretrained(PIPELINE, dtype="auto" if meta.get("dtype") == "native" else torch.float32)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"TRELLIS.2 weights not available locally: {e}")
    pipe.enable_model_cpu_offload(meta["device"])
    return pipe


@pytest.fixture(scope="module")
def shape_case(case):
    i, structure = case
    return i, structure, load_file(os.path.join(FIXTURES, f"shape_{i}.safetensors"))


def shared(coords, ref_coords):
    """(IoU of two voxel sets, our rows and the reference's rows of the voxels they share)."""
    def key(c):
        c = c.long().cpu()[:, -3:]
        return (c[:, 0] * 4096 + c[:, 1]) * 4096 + c[:, 2]

    (sa, ia), (sb, ib) = key(coords).sort(), key(ref_coords).sort()
    pos = torch.searchsorted(sb, sa).clamp_(max=sb.numel() - 1)
    hit = sb[pos] == sa
    return int(hit.sum()) / (sa.numel() + sb.numel() - int(hit.sum())), ia[hit], ib[pos[hit]]


def sparse(coords, feats, resolution, device):
    from sculptors.sparse.tensor import SparseTensor

    batch = torch.zeros(coords.shape[0], 1, dtype=torch.int32)
    return SparseTensor(torch.cat([batch, coords.int().cpu()], 1).to(device), feats.to(device), resolution)


def sampling(params):
    return dict(num_inference_steps=params["steps"], guidance_scale=params["guidance_strength"], guidance_rescale=params["guidance_rescale"],
                guidance_interval=params["guidance_interval"], shift=params["rescale_t"])


@torch.no_grad()
def test_shape_latents(full, shape_case, meta, tol):
    """Both samplings of the cascade, each on the original's voxels from the original's noise."""
    _, st, sh = shape_case
    device = meta["device"]
    for flow, coords, cond, noise, early_ref in (
            (full.shape_transformer_512, st["coords_32"][:, 1:], st["cond_512"], sh["noise_lr"], sh["slat_lr_early"]),
            (full.shape_transformer_1024, sh["coords_hr"][:, 1:], sh["cond_1024"], sh["noise_hr"], sh["slat_hr_early"])):
        early = {}

        def grab(p, stage, step, t, kwargs):
            if step == meta["early_steps"] - 1:
                early["latents"] = kwargs["latents"][0].clone()

        full._sample_latent(flow, coords, cond.to(device), noise.shape[1], None, None, noise, grab, **sampling(meta["shape_sampler"]))
        assert rel(early["latents"], early_ref) < tol[1]


@torch.no_grad()
def test_cascade_voxels(full, shape_case, meta, dec_tol):
    """The 512 latent upsampled through the decoder gives the voxels of the 1024 sampling."""
    _, st, sh = shape_case
    with full.on_device(full.shape_decoder) as decoder:
        up = decoder.upsample(sparse(st["coords_32"][:, 1:], sh["slat_lr"], 32, meta["device"]), 4)
    assert shared(up, sh["upsampled_coords"])[0] > dec_tol[0]


@torch.no_grad()
def test_shape_decoder_and_mesh(full, shape_case, meta, dec_tol):
    _, _, sh = shape_case
    resolution = int(sh["resolution"])
    mesh, subs, raw = full.decode_shape(sparse(sh["coords_hr"][:, 1:], sh["slat_hr"], resolution // 16, meta["device"]), resolution)
    iou, ours, theirs = shared(raw.coords, sh["decoded_coords"])
    assert iou > dec_tol[0]
    h, ref = raw.feats.float().cpu()[ours], sh["decoded"].float()[theirs]
    assert rel(h, ref) < dec_tol[1] and ((h[:, 3:6] > 0) == (ref[:, 3:6] > 0)).float().mean() > dec_tol[2]
    # one vertex per voxel in both; differences are in units of a voxel
    assert (mesh.vertices[ours] - sh["mesh_vertices"][theirs]).abs().mean() * resolution < dec_tol[3]
    assert abs(mesh.num_faces - sh["mesh_faces"].shape[0]) < dec_tol[4] * mesh.num_faces


@torch.no_grad()
def test_texture(full, shape_case, meta, dec_tol):
    i, _, sh = shape_case
    path = os.path.join(FIXTURES, f"texture_{i}.safetensors")
    if not os.path.isfile(path):
        pytest.skip("no texture fixtures")
    tx = load_file(path)
    resolution, device = int(sh["resolution"]), meta["device"]
    slat = sparse(sh["coords_hr"][:, 1:], sh["slat_hr"], resolution // 16, device)
    tex = full.sample_texture(sh["cond_1024"].to(device), slat, latents=tx["noise"], **sampling(meta["texture_sampler"]))
    assert rel(tex.feats, tx["slat"]) < 5e-2  # guidance is off in this stage, so the whole sampling stays close
    _, subs, _ = full.decode_shape(slat, resolution)
    coords, attrs = full.decode_texture(slat.replace(tx["slat"].to(device)), subs)
    iou, ours, theirs = shared(coords, tx["voxel_coords"])
    assert iou > dec_tol[0] and (attrs[ours] - tx["voxels"].float()[theirs]).abs().mean() < 1e-3
