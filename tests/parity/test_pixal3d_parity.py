"""Pixal3D against fixtures written by the original code (tests/parity/make_pixal3d_fixtures.py).

Run with ``pytest -m parity``; skipped when the fixtures or the weights are not on this machine.
``python tests/parity/test_pixal3d_parity.py [--output report.json]`` prints the measured numbers instead.

Every step is fed with the original's output of the step before. The conditioning (image tokens, their
projection onto the voxels, the NAF upsampler) is compared directly; flow models and samplings are
compared as for TRELLIS.2, whose tolerances and their reasons are in ``test_trellis2_parity.py``.
"""

import json
import os

import PIL.Image
import pytest
import torch
from safetensors.torch import load_file

import sculptors as sc
from sculptors.sparse.tensor import SparseTensor

pytestmark = pytest.mark.parity
FIXTURES = os.path.expanduser(os.environ.get("SCULPTORS_PIXAL3D_PARITY_DIR", "~/.cache/sculptors/parity/pixal3d"))
SOURCE = os.environ.get("SCULPTORS_PIXAL3D_SOURCE", "TencentARC/Pixal3D")  # the original repo: Hub id or local folder
CASES = range(5)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / b.norm())


def keys(coords: torch.Tensor, r: int = 4096) -> torch.Tensor:
    c = coords.long().cpu()[:, -3:]
    return (c[:, 0] * r + c[:, 1]) * r + c[:, 2]


def iou(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = set(keys(a).tolist()), set(keys(b).tolist())
    return len(a & b) / max(1, len(a | b))


def load_meta() -> dict:
    with open(os.path.join(FIXTURES, "meta.json")) as f:
        return json.load(f)


def load_pipeline(meta: dict):
    from sculptors.convert.pixal3d import convert_pixal3d

    folder = convert_pixal3d(SOURCE, naf_checkpoint=os.environ.get("SCULPTORS_NAF_CHECKPOINT"))
    pipe = sc.Pipeline.from_pretrained(folder, dtype="auto" if meta["dtype"] == "native" else torch.float32)
    pipe.enable_model_cpu_offload(meta["device"])
    return pipe


@torch.no_grad()
def measure(pipe, meta: dict, i: int) -> dict:
    """The differences to the original for case ``i``, by name."""
    device = pipe.device
    fx = load_file(os.path.join(FIXTURES, f"case_{i}.safetensors"))
    image = PIL.Image.open(os.path.join(FIXTURES, f"input_{i}.png"))
    cam = meta["cameras"][i]
    camera = dict(fov=cam["camera_angle_x"], distance=cam["distance"], mesh_scale=cam["mesh_scale"])
    t700 = torch.tensor(meta["timestep"])
    early = {}

    def grab(p, stage, step, t, kw):
        if step == meta["early_steps"] - 1:
            early["x"] = kw["latents"].clone()

    def sampling(name):
        p = meta[name]
        return dict(num_inference_steps=p["steps"], guidance_scale=p["guidance_strength"], guidance_rescale=p["guidance_rescale"],
                    guidance_interval=p["guidance_interval"], shift=p["rescale_t"])

    r = {"case": i, "tokens_lr": int(fx["coords_32"].shape[0]), "tokens_hr": int(fx["coords_hr"].shape[0]), "resolution": int(fx["resolution"])}
    from sculptors.pipelines.pixal3d.pipeline_pixal3d import camera_distance

    r["distance_abs_diff"] = abs(camera_distance(camera["fov"]) - camera["distance"])
    import numpy as np

    prepared = np.asarray(pipe.processor.prepare(image)).astype(int)
    reference = np.asarray(PIL.Image.open(os.path.join(FIXTURES, f"prepared_{i}.png")).convert("RGB")).astype(int)
    r["prepared_max_abs_diff"] = int(np.abs(prepared - reference).max()) if prepared.shape == reference.shape else -1

    # -- structure --
    flow = pipe.structure_flow
    g = torch.arange(flow.resolution)
    grid = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    enc = pipe.encode_image(image, 512, upsample=512)
    ours = pipe.project_features({k: v for k, v in enc.items() if k not in ("queries", "keys")}, grid, flow.resolution, **camera)
    r["global_512_rel"], r["proj_ss_rel"] = rel(ours[0], fx["global_512"]), rel(ours[1], fx["proj_ss"])
    # The original hands this model its projected features as a transposed view of a (channels, voxels) map, and
    # a linear layer rounds differently on that memory layout in half precision. The pipeline builds them the
    # same way; a tensor read from a file has to be laid out like that again.
    ref = (fx["global_512"].to(device), fx["proj_ss"].to(device).transpose(1, 2).contiguous().transpose(1, 2))
    noise = fx["noise_ss"].flatten(2).transpose(1, 2).to(device)
    with pipe.on_device(flow) as m:
        out = m(noise, t700, ref[0], grid, ref[1]).sample
    r["flow_ss_call_rel"] = rel(out.transpose(1, 2).reshape(fx["flow_out_ss"].shape), fx["flow_out_ss"])
    coords, latents = pipe.sample_structure(ref, 32, latents=fx["noise_ss"], callback_on_step_end=grab, **sampling("structure_sampler"))
    r["latents_ss_early_rel"] = rel(early["x"].transpose(1, 2).reshape(fx["latents_ss"].shape), fx["latents_ss_early"])
    r["latents_ss_rel"] = rel(latents, fx["latents_ss"])
    r["structure_voxels_iou"] = iou(coords, fx["coords_32"])

    # -- the upsampler --
    r["patches_512_rel"] = rel(enc["patches"], fx["patches_512"])
    with pipe.on_device(pipe.feature_upsampler) as naf:
        values = naf.attend(enc["queries"], enc["keys"], fx["patches_512"].to(device), fx["naf_pixels"].to(device), (512, 512))
    r["naf_rel"] = rel(values, fx["naf_values"])
    r["naf_corners_rel"] = rel(values[:4], fx["naf_values"][:4])

    # -- shape at 512 --
    coords32 = fx["coords_32"][:, 1:]
    ours = pipe.project_features(enc, coords32, 32, **camera)
    r["proj_512_rel"] = rel(ours[1][0], fx["proj_512"])
    r["proj_512_upsampled_half_rel"] = rel(ours[1][0][:, 1024:], fx["proj_512"][:, 1024:])
    ref = (fx["global_512"].to(device), fx["proj_512"][None].to(device))
    with pipe.on_device(pipe.shape_flow_512) as m:
        out = m(fx["noise_lr"][None].to(device), t700, ref[0], coords32.to(device), ref[1]).sample[0]
    r["flow_512_call_rel"] = rel(out, fx["flow_out_lr"])
    shape_sampling = sampling("shape_sampler")
    slat, _ = pipe.sample_shape(ref, coords32, latents=fx["noise_lr"], callback_on_step_end=grab, **shape_sampling)
    r["slat_lr_early_rel"], r["slat_lr_rel"] = rel(early["x"][0], fx["slat_lr_early"]), rel(slat.feats, fx["slat_lr"])
    resolution = int(fx["resolution"])
    r["coords_hr_iou"] = iou(pipe._coarsen(fx["upsampled_coords"][:, 1:], 512, resolution), fx["coords_hr"])

    # -- shape at the final resolution --
    coords_hr = fx["coords_hr"][:, 1:]
    enc = pipe.encode_image(image, 1024, upsample=512)
    ours = pipe.project_features(enc, coords_hr, resolution // 16, **camera)
    r["global_1024_rel"], r["proj_1024_rel"] = rel(ours[0], fx["global_1024"]), rel(ours[1][0], fx["proj_1024"])
    ref = (fx["global_1024"].to(device), fx["proj_1024"][None].to(device))
    with pipe.on_device(pipe.shape_flow_1024) as m:
        out = m(fx["noise_hr"][None].to(device), t700, ref[0], coords_hr.to(device), ref[1]).sample[0]
    r["flow_1024_call_rel"] = rel(out, fx["flow_out_hr"])
    high = pipe._sample_latent(pipe.shape_flow_1024, coords_hr, ref, 32, None, None, fx["noise_hr"], grab, **shape_sampling)
    r["slat_hr_early_rel"] = rel(early["x"][0], fx["slat_hr_early"])
    r["slat_hr_rel"] = rel(pipe.shape_decoder.denormalize(high), fx["slat_hr"])

    # -- texture --
    enc = pipe.encode_image(image, 1024, upsample=1024)
    ours = pipe.project_features(enc, coords_hr, resolution // 16, **camera)
    r["proj_tex_rel"] = rel(ours[1][0], fx["proj_tex"])
    del enc
    ref = (fx["global_1024"].to(device), fx["proj_tex"][None].to(device))
    batch = torch.zeros(coords_hr.shape[0], 1, dtype=torch.int32)
    shape_slat = SparseTensor(torch.cat([batch, coords_hr.int()], 1).to(device), fx["slat_hr"].to(device), resolution // 16)
    shape_cond = pipe.shape_decoder.normalize(shape_slat.feats)
    with pipe.on_device(pipe.texture_flow_1024) as m:
        out = m(torch.cat([fx["noise_tex"].to(device), shape_cond], -1)[None], t700, ref[0], coords_hr.to(device), ref[1]).sample[0]
    r["flow_tex_call_rel"] = rel(out, fx["flow_out_tex"])
    tex = pipe.sample_texture(ref, shape_slat, latents=fx["noise_tex"], callback_on_step_end=grab, **sampling("texture_sampler"))
    r["slat_tex_early_rel"], r["slat_tex_rel"] = rel(early["x"][0], fx["slat_tex_early"]), rel(tex.feats, fx["slat_tex"])
    return r


# name -> largest allowed value (or smallest, for an IoU), per precision of the fixtures. Measured on an RTX PRO 6000:
# the conditioning agrees to float32 rounding (3e-7 where the upsampler or a bilinear read is involved, exactly
# elsewhere); in the released precision every flow call and every sampling equals the original's bit for bit; in
# float32 a flow call differs by the 1-2% that the same call repeated differs by on that GPU.
_CONDITIONING = {"distance_abs_diff": 0.0, "prepared_max_abs_diff": 0, "global_512_rel": 1e-6, "proj_ss_rel": 1e-6, "patches_512_rel": 1e-6,
                 "naf_rel": 1e-5, "naf_corners_rel": 1e-5, "proj_512_rel": 1e-5, "proj_512_upsampled_half_rel": 1e-5,
                 "global_1024_rel": 1e-6, "proj_1024_rel": 1e-5, "proj_tex_rel": 1e-5, "coords_hr_iou": 1.0}
_FLOWS = ("flow_ss_call_rel", "flow_512_call_rel", "flow_1024_call_rel", "flow_tex_call_rel")
_EARLY = ("latents_ss_early_rel", "slat_lr_early_rel", "slat_hr_early_rel", "slat_tex_early_rel")
_FINAL = ("latents_ss_rel", "slat_lr_rel", "slat_hr_rel", "slat_tex_rel")
LIMITS = {
    "native": {**_CONDITIONING, **{k: 1e-6 for k in _FLOWS + _EARLY + _FINAL}, "structure_voxels_iou": 1.0},
    "float32": {**_CONDITIONING, **{k: 5e-2 for k in _FLOWS}, **{k: 3e-2 for k in _EARLY}, "structure_voxels_iou": 0.9},
}


@pytest.fixture(scope="module")
def meta():
    if not os.path.isfile(os.path.join(FIXTURES, "meta.json")):
        pytest.skip(f"no fixtures in {FIXTURES}")
    return load_meta()


@pytest.fixture(scope="module")
def pipe(meta):
    try:
        return load_pipeline(meta)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Pixal3D weights not available: {e}")


@pytest.mark.parametrize("i", CASES)
def test_matches_the_original(pipe, meta, i):
    if not os.path.isfile(os.path.join(FIXTURES, f"case_{i}.safetensors")):
        pytest.skip(f"no case {i}")
    r = measure(pipe, meta, i)
    limits = LIMITS[meta["dtype"]]
    bad = {k: (r[k], limit) for k, limit in limits.items() if (r[k] < limit if k.endswith("_iou") else r[k] > limit)}
    assert not bad, bad


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    args = parser.parse_args()
    meta_ = load_meta()
    pipe_ = load_pipeline(meta_)
    cases = []
    for i_ in CASES:
        if os.path.isfile(os.path.join(FIXTURES, f"case_{i_}.safetensors")):
            cases.append(measure(pipe_, meta_, i_))
            print(json.dumps(cases[-1]), flush=True)
    if args.output:
        with open(args.output, "w") as f:
            json.dump({"meta": {k: meta_[k] for k in ("reference_commit", "device", "dtype", "torch", "natten")}, "cases": cases}, f, indent=2)
