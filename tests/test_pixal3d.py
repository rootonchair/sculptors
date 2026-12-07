"""Pixal3D with tiny configurations and random weights: projection, NAF upsampling, the stages."""

import math

import pytest
import torch
import torch.nn.functional as F

import sculptors as sc
import sculptors.testing
from sculptors.models.transformers.transformer_trellis2 import Trellis2FlowTransformer
from sculptors.models.upsamplers.upsampler_naf import NAFUpsampler
from sculptors.models.autoencoders.autoencoder_trellis2 import Trellis2StructureDecoder
from sculptors.pipelines.pixal3d.pipeline_pixal3d import Pixal3DPipeline, _bilinear, camera_distance, project_voxels
from sculptors.pipelines.trellis2 import Trellis2ImageProcessor

from test_trellis2 import tiny_decoder


def test_camera_frames_the_unit_cube():
    fov = 0.6
    d = camera_distance(fov)
    assert d == pytest.approx(0.5 / math.tan(fov / 2), rel=1e-6)
    assert camera_distance(fov, mesh_scale=2.0) == pytest.approx(d / 2, rel=1e-6)
    # a 17^3 grid has a node in the middle; grid y is up in the image and grid z points at the camera
    coords = torch.tensor([[0, 8, 8], [16, 8, 8], [8, 16, 8], [8, 8, 8], [0, 8, 16], [0, 8, 0]])
    p = project_voxels(coords, 17, fov, d, image_resolution=512)
    edge = lambda pixel: (pixel + 0.5) / 512 * 2 - 1  # noqa: E731
    assert torch.allclose(p[0], torch.tensor([edge(0.0), edge(256.0)]), atol=1e-5)  # left side of the middle slice: pixel 0
    assert torch.allclose(p[1], torch.tensor([edge(512.0), edge(256.0)]), atol=1e-5)
    assert torch.allclose(p[2], torch.tensor([edge(256.0), edge(0.0)]), atol=1e-5)  # top
    assert torch.allclose(p[3], torch.tensor([edge(256.0), edge(256.0)]), atol=1e-5)
    assert p[4, 0] < p[0, 0] < p[5, 0]  # perspective: the near corner lands further out than the far one


def test_bilinear_matches_grid_sample():
    torch.manual_seed(0)
    fmap, points = torch.randn(1, 5, 6, 7), torch.rand(40, 2) * 2.4 - 1.2  # some outside: border padding
    ref = F.grid_sample(fmap, points[None, :, None], mode="bilinear", align_corners=False, padding_mode="border")[0, :, :, 0].T
    pixels, weights = _bilinear(points, 6, 7)
    assert torch.allclose((fmap[0][:, pixels[..., 0], pixels[..., 1]].permute(1, 2, 0) * weights[..., None]).sum(1), ref, atol=1e-5)


def _window_start(i: int, length: int, kernel: int, dilation: int) -> int:
    """First neighbour of position ``i`` in NATTEN's neighbourhood attention."""
    nh = kernel // 2
    if dilation <= 1:
        return max(i - nh, 0) + (i + nh >= length) * (length - i - nh - 1)
    ni = i - nh * dilation
    if ni < 0:
        return i % dilation
    if i + nh * dilation >= length:
        imodd, a = i % dilation, (length // dilation) * dilation
        b = length - a
        return length - b + imodd - 2 * nh * dilation if imodd < b else a + imodd - kernel * dilation
    return ni


def test_naf_is_neighbourhood_attention_over_the_nearest_patches():
    torch.manual_seed(0)
    naf = NAFUpsampler(dim=32, heads_attn=4, heads_rope=4, kernel_size=3, img_layers=1).eval()
    image, feats, size = torch.rand(1, 3, 16, 20), torch.randn(1, 8, 4, 5), (8, 10)
    with torch.no_grad():
        out = naf(image, feats, size).sample
        assert out.shape == (1, 8, 8, 10)
        # the original's formulation: keys and values copied to the output size, attention over dilated neighbours
        q, keys = naf.queries_and_keys(image, (4, 5), size)
        k = F.interpolate(keys.permute(2, 0, 1)[None], size=size, mode="nearest-exact")[0].permute(1, 2, 0)
        v = F.interpolate(feats, size=size, mode="nearest-exact")[0].permute(1, 2, 0)
        ref = torch.zeros(8, 10, 8)
        for i in range(8):
            for j in range(10):
                rows = [_window_start(i, 8, 3, 2) + 2 * n for n in range(3)]
                cols = [_window_start(j, 10, 3, 2) + 2 * n for n in range(3)]
                kk = torch.stack([k[r, c] for r in rows for c in cols]).reshape(9, 4, 8)
                vv = torch.stack([v[r, c] for r in rows for c in cols]).reshape(9, 4, 2)
                attn = ((q[i, j].reshape(1, 4, 8) * kk).sum(-1) * 8 ** -0.5).softmax(0)
                ref[i, j] = (attn[..., None] * vv).sum(0).reshape(-1)
        assert torch.allclose(out[0].permute(1, 2, 0), ref, atol=1e-5)
        pixels = torch.tensor([[0, 0], [7, 9], [3, 4]])
        assert torch.allclose(naf.upsample_at(image, feats, size, pixels), out[0][:, pixels[:, 0], pixels[:, 1]].T, atol=1e-6)
        assert torch.allclose(naf(image, torch.ones(1, 8, 4, 5), size).sample, torch.ones(1, 8, 8, 10), atol=1e-5)
    with pytest.raises(ValueError, match="multiple"):
        naf(image, feats, (9, 10))


def test_projected_attention_adds_per_token_features():
    torch.manual_seed(0)
    kw = dict(resolution=4, in_channels=8, out_channels=8, model_channels=48, cond_channels=24, num_blocks=2, num_heads=4, mlp_ratio=2.0)
    model = Trellis2FlowTransformer(proj_channels=16, **kw).eval()
    assert "blocks.0.cross_attn.proj_linear.weight" in model.state_dict()
    assert "blocks.0.cross_attn.cross_attn_block.to_q.weight" in model.state_dict()
    coords = torch.stack(torch.meshgrid(*[torch.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)
    x, cond, proj = torch.randn(1, 64, 8), torch.randn(1, 5, 24), torch.randn(1, 64, 16)
    with torch.no_grad():
        out = model(x, torch.tensor(300.0), cond, coords, proj).sample
        perm = torch.randperm(64)
        assert torch.allclose(model(x[:, perm], torch.tensor(300.0), cond, coords[perm], proj[:, perm]).sample, out[:, perm], atol=1e-5)
        assert not torch.allclose(model(x, torch.tensor(300.0), cond, coords, proj.flip(1)).sample, out, atol=1e-3)
    with pytest.raises(ValueError, match="projected_states"):
        model(x, torch.tensor(300.0), cond, coords)
    with pytest.raises(ValueError, match="projected_states"):
        Trellis2FlowTransformer(**kw)(x, torch.tensor(300.0), cond, coords, proj)


def test_stages_run_with_tiny_models():
    torch.manual_seed(0)
    flow = lambda cin, cout, r, proj: Trellis2FlowTransformer(  # noqa: E731
        resolution=r, in_channels=cin, out_channels=cout, model_channels=48, cond_channels=24, num_blocks=1, num_heads=4,
        mlp_ratio=2.0, proj_channels=proj).eval()
    pipe = Pixal3DPipeline(
        processor=Trellis2ImageProcessor(size=32, crop_scale=1.1),
        image_encoder=sculptors.testing.PatchImageEncoder(image_size=32, patch_size=8, dim=24, depth=1, num_heads=4),
        structure_flow=flow(8, 8, 4, 24),
        structure_decoder=Trellis2StructureDecoder(latent_channels=8, channels=(16, 8, 4), num_res_blocks=1, num_res_blocks_middle=1).eval(),
        shape_flow_512=flow(4, 4, 32, 48), shape_flow_1024=flow(4, 4, 64, 48), shape_decoder=tiny_decoder(out_channels=7),
        texture_flow_1024=flow(8, 4, 64, 48), texture_decoder=tiny_decoder(out_channels=6, pred_subdiv=False),
        scheduler=sc.FlowMatchEulerScheduler(timestep_scale=1000.0),
        feature_upsampler=NAFUpsampler(dim=32, kernel_size=3, img_layers=1).eval(),
    )
    # The tiny encoder is not a transformers model: build what ``encode_image`` returns by hand.
    patches, image = torch.randn(1, 24, 4, 4), torch.rand(1, 3, 64, 64)
    coarse = {"global": torch.randn(1, 5, 24), "patches": patches, "size": 64}
    queries, keys = pipe.feature_upsampler.queries_and_keys(image, (4, 4), (16, 16))
    fine = {**coarse, "queries": queries, "keys": keys}
    camera = dict(fov=0.7)
    grid = torch.stack(torch.meshgrid(*[torch.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cond = pipe.project_features(coarse, grid, 4, **camera)
    assert cond[0].shape == (1, 5, 24) and cond[1].shape == (1, 64, 24)
    coords, _ = pipe.sample_structure(cond, 8, num_inference_steps=2, generator=torch.Generator().manual_seed(0))
    cond = pipe.project_features(fine, coords, 8, **camera)
    assert cond[1].shape == (1, coords.shape[0], 48)
    # the second half is the upsampled map read at the same points
    dense = pipe.feature_upsampler(image, patches, (16, 16)).sample
    points = project_voxels(coords, 8, 0.7, camera_distance(0.7), image_resolution=64)
    ref = F.grid_sample(dense, points[None, :, None], mode="bilinear", align_corners=False, padding_mode="border")[0, :, :, 0].T
    assert torch.allclose(cond[1][0, :, 24:], ref, atol=1e-5)

    seen = {}

    def cond_hr(voxels, resolution):
        seen["resolution"] = resolution
        return pipe.project_features(fine, voxels, resolution // 16, **camera)

    slat, resolution = pipe.sample_shape(cond, coords, cond_hr, resolution=1024, num_inference_steps=2,
                                         generator=torch.Generator().manual_seed(0))
    assert resolution == seen["resolution"] == 1024 and slat.feats.shape[1] == 4 and slat.coords[:, 1:].max() < 64
    mesh, subs, raw = pipe.decode_shape(slat, 64)
    tex = pipe.sample_texture(pipe.project_features(fine, slat.coords[:, 1:], 64, **camera), slat, num_inference_steps=2,
                              generator=torch.Generator().manual_seed(0))
    voxel_coords, attrs = pipe.decode_texture(tex, subs)
    assert attrs.shape == (raw.feats.shape[0], 6)
    # voxels are rounded onto the nodes of the coarser grid, not floored as in TRELLIS.2
    assert Pixal3DPipeline._coarsen(torch.tensor([[0, 255, 511]]), 512, 1024).tolist() == [[0, 31, 63]]


def test_stored_rotary_phases_survive_casts_and_are_used():
    torch.manual_seed(0)
    kw = dict(resolution=4, in_channels=8, out_channels=8, model_channels=48, cond_channels=24, num_blocks=2, num_heads=4, mlp_ratio=2.0)
    model = Trellis2FlowTransformer(stored_phases=True, **kw).eval()
    plain = Trellis2FlowTransformer(**kw).eval()
    plain.load_state_dict(model.state_dict(), strict=False)
    coords = torch.stack(torch.meshgrid(*[torch.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)
    x, cond, t = torch.randn(1, 64, 8), torch.randn(1, 5, 24), torch.tensor(300.0)
    with torch.no_grad():
        assert torch.equal(model(x, t, cond, coords).sample, plain(x, t, cond, coords).sample)  # freshly made, they are the computed ones
        model.cast(torch.bfloat16).to(torch.float32)  # a dtype cast must not turn the complex table into real numbers
        plain.cast(torch.bfloat16).to(torch.float32)  # the weights are rounded by it: do the same to both
        assert model.rope_phases.dtype == torch.complex64
        assert torch.equal(model(x, t, cond, coords).sample, plain(x, t, cond, coords).sample)
        model.rope_phases[::2].mul_(1j)  # every other token: a rotation common to all would cancel in the attention
        assert not torch.allclose(model(x, t, cond, coords).sample, plain(x, t, cond, coords).sample, atol=1e-3)
        # any other set of voxels gets computed phases
        assert torch.equal(model(x[:, :10], t, cond, coords[:10]).sample, plain(x[:, :10], t, cond, coords[:10]).sample)
