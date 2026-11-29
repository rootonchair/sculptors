"""TRELLIS.2 (stage 1 so far) with tiny configurations and random weights."""

import numpy as np
import PIL.Image
import pytest
import torch

import sculptors as sc
from sculptors.models.transformer_trellis2 import Trellis2FlowTransformer, rope_phases
from sculptors.models.vae_trellis2 import Trellis2StructureDecoder
from sculptors.pipelines.trellis2 import Trellis2ImageProcessor, Trellis2Pipeline
from sculptors.pipelines.trellis2.pipeline_trellis2 import guided_velocity


def tiny_flow(**kwargs):
    torch.manual_seed(0)
    return Trellis2FlowTransformer(resolution=4, in_channels=8, out_channels=8, model_channels=48, cond_channels=24,
                                   num_blocks=2, num_heads=4, mlp_ratio=2.0, **kwargs).eval()


def cutout(size=96):
    rng = np.random.default_rng(0)
    arr = (rng.random((size, size, 4)) * 255).astype(np.uint8)
    arr[..., 3] = 0
    arr[20:70, 30:60, 3] = 255
    return PIL.Image.fromarray(arr, "RGBA")


def test_flow_transformer_shapes_and_position_dependence():
    model = tiny_flow()
    coords = torch.stack(torch.meshgrid(*[torch.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)
    x, cond = torch.randn(2, 64, 8), torch.randn(2, 5, 24)
    with torch.no_grad():
        out = model(x, torch.tensor(300.0), cond, coords)
        assert out.shape == (2, 64, 8)
        perm = torch.randperm(64)  # tokens are a set: moving a token with its coordinate moves its output
        assert torch.allclose(model(x[:, perm], torch.tensor(300.0), cond, coords[perm]), out[:, perm], atol=1e-5)
        assert not torch.allclose(model(x, torch.tensor(300.0), cond, coords.flip(0)), out, atol=1e-3)
        assert not torch.allclose(model(x, torch.tensor(900.0), cond, coords), out, atol=1e-3)


def test_rope_depends_on_relative_position_only():
    coords = torch.randint(0, 40, (10, 3))
    q, k = torch.randn(10, 12), torch.randn(10, 12)

    def scores(c):
        ph = rope_phases(c, 12)
        qc, kc = torch.view_as_complex(q.reshape(10, 6, 2)) * ph, torch.view_as_complex(k.reshape(10, 6, 2)) * ph
        return (qc[:, None] * kc[None].conj()).real.sum(-1)

    assert rope_phases(coords, 12).shape == (10, 6) and torch.allclose(rope_phases(coords, 12).abs(), torch.ones(10, 6))
    assert torch.allclose(scores(coords), scores(coords + torch.tensor([7, -3, 11])), atol=1e-3)


def test_structure_decoder_upsamples_four_times():
    torch.manual_seed(0)
    decoder = Trellis2StructureDecoder(latent_channels=8, channels=(16, 8, 4), num_res_blocks=1, num_res_blocks_middle=1).eval()
    with torch.no_grad():
        assert decoder(torch.randn(1, 8, 4, 4, 4)).shape == (1, 1, 16, 16, 16)


def test_processor_crops_to_the_object_on_black():
    proc = Trellis2ImageProcessor(size=32)
    prepared = np.asarray(proc.prepare(cutout()))
    assert prepared.shape == (48, 48, 3)  # square around the 50 x 30 object: twice half of its longer side minus one
    assert (prepared[:, :9] == 0).all() and (prepared[:, 40:] == 0).all() and prepared[:, 12:38].any()
    out = proc(images=[cutout(), cutout()], size=64)
    assert out.pixel_values.shape == (2, 3, 64, 64) and proc(images=cutout()).pixel_values.shape == (1, 3, 32, 32)
    with pytest.warns(UserWarning, match="no usable alpha"):
        proc(images=cutout().convert("RGB"))
    half = torch.zeros(96, 96)
    half[:, :48] = 1
    assert proc.prepare(cutout().convert("RGB"), half).size == (94, 94)  # a mask replaces the alpha channel


def test_guidance_interval_and_rescale():
    x, cond = torch.randn(1, 6, 4), torch.ones(1, 2, 3)
    calls = []

    def model(c):
        calls.append(float(c.sum()))
        return x * 0.5 + c.sum()

    assert torch.equal(guided_velocity(model, x, 0.5, cond, 7.5, 0.7, (0.6, 1.0)), model(cond))  # outside the interval
    assert torch.equal(guided_velocity(model, x, 0.8, cond, 1.0), model(cond))
    calls.clear()
    plain = guided_velocity(model, x, 0.8, cond, 3.0, 0.0, (0.6, 1.0))
    assert calls == [6.0, 0.0] and torch.allclose(plain, 3 * (x * 0.5 + 6) - 2 * (x * 0.5))
    rescaled = guided_velocity(model, x, 0.8, cond, 3.0, 1.0, (0.6, 1.0))
    clean = lambda v: (1 - 1e-5) * x - (1e-5 + (1 - 1e-5) * 0.8) * v  # noqa: E731
    assert torch.allclose(clean(rescaled).std(), clean(model(cond)).std(), rtol=1e-4)  # full rescale restores the spread


def test_sampler_shift_override():
    sampler = sc.FlowMatchEulerSampler(shift=1.0, timestep_scale=1000.0)
    sampler.set_timesteps(12, shift=3.0)
    assert abs(float(sampler.sigmas[8]) - 0.6) < 1e-6 and float(sampler.timesteps[0]) == 1000.0
    sampler.set_timesteps(12)
    assert abs(float(sampler.sigmas[8]) - 1 / 3) < 1e-6


def test_structure_stage_runs_and_is_reproducible():
    torch.manual_seed(0)
    pipe = Trellis2Pipeline(
        processor=Trellis2ImageProcessor(size=32),
        image_encoder=sc.PatchImageEncoder(image_size=32, patch_size=8, dim=24, depth=1, num_heads=4),
        structure_flow=tiny_flow(),
        structure_decoder=Trellis2StructureDecoder(latent_channels=8, channels=(16, 8, 4), num_res_blocks=1, num_res_blocks_middle=1).eval(),
        sampler=sc.FlowMatchEulerSampler(timestep_scale=1000.0),
    )
    cond = torch.randn(1, 6, 24)
    steps = []
    coords, latents = pipe.sample_structure(cond, resolution=8, num_inference_steps=3, generator=torch.Generator().manual_seed(1),
                                            callback_on_step_end=lambda p, i, t, kw: steps.append(i))
    again, _ = pipe.sample_structure(cond, resolution=8, num_inference_steps=3, generator=torch.Generator().manual_seed(1))
    assert steps == [0, 1, 2] and latents.shape == (1, 8, 4, 4, 4)
    assert coords.shape[1] == 3 and coords.max() < 8 and torch.equal(coords, again)
    fine, _ = pipe.sample_structure(cond, resolution=16, num_inference_steps=3, generator=torch.Generator().manual_seed(1))
    assert {tuple(c) for c in (fine // 2).tolist()} == {tuple(c) for c in coords.tolist()}  # coarse = any fine voxel occupied
