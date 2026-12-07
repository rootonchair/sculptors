"""TripoSG port with tiny random weights: plumbing, loading and the pieces it shares with other vecset models.

Agreement with the released model is checked in tests/parity/test_triposg_parity.py.
"""

import json

import numpy as np
import PIL.Image
import pytest
import torch

import sculptors as sc
import sculptors.testing
from sculptors.geom import extract_surface, sample_field
from sculptors.models.transformers.transformer_triposg import Attention
from sculptors.models.autoencoders.autoencoder_triposg import farthest_point_sample
from sculptors.pipelines.triposg.pipeline_triposg import TripoSGOutput


def tiny_triposg():
    torch.manual_seed(0)
    pipe = sc.TripoSGPipeline(
        processor=sc.TripoSGImageProcessor(size=32, resize_shortest_edge=36),
        image_encoder=sculptors.testing.PatchImageEncoder(image_size=32, patch_size=8, dim=24, depth=1, num_heads=4),
        transformer=sc.TripoSGTransformer(num_attention_heads=4, width=32, in_channels=8, num_layers=5, cross_attention_dim=24),
        vae=sc.TripoSGVAE(latent_channels=8, num_attention_heads=4, width_encoder=32, width_decoder=32,
                          num_layers_encoder=1, num_layers_decoder=1),
        scheduler=sc.FlowMatchEulerScheduler(timestep_scale=1000.0, prediction="data_minus_noise"),
    )
    for m in pipe._modules():
        m.eval()
    return pipe


@pytest.fixture(scope="module")
def pipe():
    return tiny_triposg()


@pytest.fixture(scope="module")
def cutout():
    """RGBA image: an opaque disc on a transparent background."""
    rng = np.random.RandomState(0)
    arr = (rng.rand(80, 100, 4) * 255).astype(np.uint8)
    yy, xx = np.mgrid[:80, :100]
    arr[..., 3] = np.where((yy - 45) ** 2 + (xx - 40) ** 2 < 20 ** 2, 255, 0)
    return PIL.Image.fromarray(arr, "RGBA")


def test_scheduler_data_minus_noise_reaches_data():
    """With the exact direction x0 - noise the scheduler lands on x0, and the model sees t * 1000."""
    x0, noise = torch.randn(4, 3), torch.randn(4, 3)
    s = sc.FlowMatchEulerScheduler(timestep_scale=1000.0, prediction="data_minus_noise")
    s.set_timesteps(5)
    assert torch.allclose(s.timesteps, torch.tensor([1000.0, 800.0, 600.0, 400.0, 200.0]))
    x = noise.clone()
    for t in s.timesteps:
        x = s.step(x0 - noise, t, x).prev_sample
    assert torch.allclose(x, x0, atol=1e-5)
    assert torch.allclose(s.scale_noise(x0, 500.0, noise), 0.5 * (x0 + noise))


def test_attention_head_layout():
    """Heads are cut out of the concatenated [q, k, v] before q / k / v are separated."""
    torch.manual_seed(0)
    attn, x = Attention(12, heads=2), torch.randn(1, 5, 12)
    qkv = torch.cat([attn.to_q(x), attn.to_k(x), attn.to_v(x)], -1)  # (1, 5, 36): head 0 is [:18], head 1 is [18:]
    outs = []
    for head in qkv.split(18, -1):
        q, k, v = head.split(6, -1)
        outs.append(torch.softmax(q @ k.transpose(1, 2) / 6 ** 0.5, -1) @ v)
    assert torch.allclose(attn(x), attn.to_out[0](torch.cat(outs, -1)), atol=1e-6)


def test_sample_field_matches_dense_sampling():
    """Refining only near the surface gives the same mesh as sampling the whole lattice."""
    calls = []

    def field(p):
        calls.append(p.shape[0])
        return torch.minimum((p - torch.tensor([0.3, 0.0, 0.0])).norm(dim=-1) - 0.45, (p + 0.35).norm(dim=-1) - 0.3)

    sparse = sample_field(field, bounds=1.0, resolution=128, coarse_resolution=32)
    assert sparse.is_sparse and sparse.resolution == 129 and sum(calls) < 0.2 * 129 ** 3
    dense = sample_field(field, bounds=1.0, resolution=128, coarse_resolution=128)
    a, b = extract_surface(sparse), extract_surface(dense)
    assert a.num_faces == b.num_faces and torch.allclose(a.vertices, b.vertices, atol=1e-6)
    assert sc.geom.is_watertight(a)


def test_sample_field_closes_surfaces_the_refinement_left_open():
    """A sheet thinner than a coarse cell is found only in places; following it closes the mesh."""
    def field(p):  # a thin tilted plate next to a ball
        q = p @ torch.tensor([[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
        plate = torch.stack([q[:, 0].abs() - 0.6, q[:, 1].abs() - 0.012, q[:, 2].abs() - 0.6], -1).amax(-1)
        return torch.minimum(plate, (p - torch.tensor([0.0, 0.0, 0.75])).norm(dim=-1) - 0.2)

    kwargs = dict(bounds=1.0, resolution=128, coarse_resolution=16, band=None)
    open_mesh = extract_surface(sample_field(field, close=False, **kwargs))
    closed = extract_surface(sample_field(field, **kwargs))
    assert sc.geom.topology_report(open_mesh)["boundary_edges"] > 0
    assert sc.geom.topology_report(closed)["boundary_edges"] == 0 and closed.num_faces > open_mesh.num_faces


def test_farthest_point_sample_spreads():
    pts = torch.rand(500, 3)
    idx = farthest_point_sample(pts, 50)
    assert idx[0] == 0 and idx.unique().numel() == 50
    chosen = pts[idx]
    spread = torch.cdist(chosen, chosen).fill_diagonal_(9).min()
    assert spread > torch.cdist(pts[:50], pts[:50]).fill_diagonal_(9).min()


def test_image_processor_matches_bit_image_processor(cutout):
    """Resize and normalise as the DINOv2 BitImageProcessor the model was trained with."""
    transformers = pytest.importorskip("transformers")
    proc = sc.TripoSGImageProcessor()
    out = proc(images=cutout)
    assert out.pixel_values.shape == (1, 3, 224, 224) and out.masks.shape == (1, 224, 224)

    # The same crop by hand: composite on white, box 40x40 (39 wide: the disc is open), pad, then the transformers processor.
    arr = np.asarray(cutout).astype(np.float32) / 255
    alpha = arr[..., 3:]
    ys, xs = np.nonzero(alpha[..., 0])
    x, y, w, h = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    comp = (arr[..., :3] * alpha + (1 - alpha))[y:y + h, x:x + w]
    pad_y = int(h * 0.1) if h >= w else int(int(w * 0.1) + (w - h) / 2)
    pad_x = int(pad_y + (h - w) / 2) if h >= w else int(w * 0.1)
    square = np.pad(comp, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), constant_values=1.0)
    ref = transformers.BitImageProcessor(
        size={"shortest_edge": 256}, crop_size={"height": 224, "width": 224}, resample=3,
        image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225],
    )(PIL.Image.fromarray((square * 255).astype(np.uint8)), return_tensors="pt").pixel_values
    # Within one 8-bit level: newer transformers versions resize on tensors, the original (and this port) with PIL.
    diff = (out.pixel_values - ref).abs()
    assert diff.max() < 1.01 / 255 / 0.224 and diff.mean() < 1e-3
    assert out.masks[0, 112, 112] == 1 and out.masks[0, 0, 0] == 0


def test_image_processor_masks_and_no_alpha(cutout):
    proc = sc.TripoSGImageProcessor(size=32, resize_shortest_edge=36)
    rgb = cutout.convert("RGB")
    with pytest.warns(UserWarning, match="whole image"):
        whole = proc(images=rgb).pixel_values
    mask = torch.as_tensor(np.asarray(cutout)[..., 3] / 255.0)
    assert torch.allclose(proc(images=rgb, masks=mask).pixel_values, proc(images=cutout).pixel_values)
    assert not torch.allclose(whole, proc(images=cutout).pixel_values)
    with pytest.raises(ValueError, match="empty"):
        proc(images=rgb, masks=torch.zeros(80, 100))


def test_pipeline_outputs(pipe, cutout, gen):
    out = pipe(image=cutout, num_inference_steps=2, generator=gen, num_tokens=16, resolution=32, output_type="latent")
    assert isinstance(out, TripoSGOutput) and out.meshes is None and out.latents.shape == (1, 16, 8)
    steps = []
    grids = pipe(image=cutout, num_inference_steps=3, guidance_scale=1.0, latents=torch.randn(1, 16, 8), resolution=32,
                 output_type="sdf", callback_on_step_end=lambda p, stage, i, t, kw: steps.append(float(t))).sdfs
    assert steps == pytest.approx([1000.0, 2000 / 3, 1000 / 3]) and grids[0].is_sparse and grids[0].resolution == 33
    mesh = pipe(image=[cutout, cutout], num_inference_steps=2, generator=gen, num_tokens=16, resolution=32, return_dict=False)[0]
    assert len(mesh) == 2 and all(isinstance(m, sc.Mesh) for m in mesh)


def test_pipeline_is_reproducible_and_roundtrips(pipe, cutout, tmp_path):
    kwargs = dict(image=cutout, num_inference_steps=2, num_tokens=16, output_type="latent")
    a = pipe(generator=torch.Generator("cpu").manual_seed(3), **kwargs).latents
    pipe.save_pretrained(str(tmp_path))
    with open(tmp_path / "sculptors_index.json") as f:
        index = json.load(f)
    assert index["_class_name"] == "TripoSGPipeline" and index["components"]["background_remover"] is None
    loaded = sc.Pipeline.from_pretrained(str(tmp_path))
    assert isinstance(loaded, sc.TripoSGPipeline) and isinstance(loaded.processor, sc.TripoSGImageProcessor)
    assert loaded.scheduler.config["prediction"] == "data_minus_noise"
    b = loaded(generator=torch.Generator("cpu").manual_seed(3), **kwargs).latents
    assert torch.allclose(a, b, atol=1e-6)


def test_vae_encode_decode_shapes(pipe):
    surface = torch.nn.functional.normalize(torch.randn(1, 400, 3), dim=-1)
    latents = pipe.vae.encode(torch.cat([surface * 0.5, surface], -1), num_tokens=16, generator=torch.Generator().manual_seed(0)).latents
    assert latents.shape == (1, 16, 8)
    points = torch.rand(1, 70, 3) * 2 - 1
    logits = pipe.vae.decode(latents, points, chunk_size=32).sample
    assert logits.shape == (1, 70) and torch.allclose(logits, pipe.vae.decode(latents, points).sample, atol=1e-5)


def test_converter_is_registered():
    from sculptors.convert import find_converter

    assert find_converter("VAST-AI/TripoSG") is not None and find_converter("vast-ai/triposg") is not None


def test_auto_is_the_default_dtype_and_is_the_recorded_precision(tmp_path):
    """Loading without a dtype gives the precision the authors run the model in; the image encoder follows the index."""
    transformers = pytest.importorskip("transformers")
    encoder = transformers.Dinov2Model(transformers.Dinov2Config(hidden_size=24, num_hidden_layers=1, num_attention_heads=4,
                                                                 image_size=32, patch_size=8))
    pipe = sc.TripoSGPipeline(
        processor=sc.TripoSGImageProcessor(size=32, resize_shortest_edge=36), image_encoder=encoder,
        transformer=sc.TripoSGTransformer(num_attention_heads=4, width=32, in_channels=8, num_layers=5, cross_attention_dim=24,
                                          torso_dtype="float16"),
        vae=sc.TripoSGVAE(latent_channels=8, num_attention_heads=4, width_encoder=32, width_decoder=32, num_layers_encoder=1,
                          num_layers_decoder=1, torso_dtype="float16"),
        scheduler=sc.FlowMatchEulerScheduler(timestep_scale=1000.0, prediction="data_minus_noise"))
    pipe._released_dtype = "float16"  # as the converter writes it into the index
    pipe.save_pretrained(str(tmp_path))
    with open(tmp_path / "sculptors_index.json") as f:
        assert json.load(f)["_dtype"] == "float16"

    def dtypes(p):
        return p.transformer.dtype, p.vae.dtype, p.image_encoder.dtype

    assert dtypes(sc.Pipeline.from_pretrained(str(tmp_path))) == (torch.float16,) * 3  # the default
    assert dtypes(sc.Pipeline.from_pretrained(str(tmp_path), dtype="auto")) == (torch.float16,) * 3
    assert dtypes(sc.Pipeline.from_pretrained(str(tmp_path), dtype=None)) == (torch.float32,) * 3
    assert dtypes(sc.Pipeline.from_pretrained(str(tmp_path), dtype=torch.float32)) == (torch.float32,) * 3
    assert sc.TripoSGTransformer.from_pretrained(str(tmp_path), subfolder="transformer").dtype == torch.float16
    again = sc.Pipeline.from_pretrained(str(tmp_path))
    again.save_pretrained(str(tmp_path / "again"))  # the record survives a load and a save
    assert dtypes(sc.Pipeline.from_pretrained(str(tmp_path / "again"))) == (torch.float16,) * 3
