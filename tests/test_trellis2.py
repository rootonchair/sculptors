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


# -- stages 2 and 3 -------------------------------------------------------------
from sculptors.geom.dual_grid import flexible_dual_grid_to_mesh  # noqa: E402
from sculptors.models.vae_trellis2 import Trellis2SparseDecoder, channel_to_space  # noqa: E402
from sculptors.sparse.tensor import SparseTensor  # noqa: E402


def tiny_decoder(**kwargs):
    torch.manual_seed(0)
    return Trellis2SparseDecoder(model_channels=(32, 16, 8), latent_channels=4, num_blocks=(1, 1, 0), **kwargs).eval()


def test_channel_to_space_places_children():
    coords = torch.tensor([[0, 1, 2, 3], [0, 0, 0, 0]])
    feats = torch.arange(2 * 16, dtype=torch.float32).reshape(2, 16)  # 8 children x 2 channels
    children = torch.zeros(2, 8, dtype=torch.bool)
    children[0, [1, 6]] = True  # child 1 = +x, child 6 = +y +z
    out = channel_to_space(SparseTensor(coords, feats, 4), children)
    assert out.resolution == 8 and out.coords.tolist() == [[0, 3, 4, 6], [0, 2, 5, 7]]
    assert out.feats.tolist() == [[2.0, 3.0], [12.0, 13.0]]  # the second voxel had no children and is gone


def test_sparse_decoder_and_texture_follows_shape_subdivisions():
    shape, texture = tiny_decoder(out_channels=7), tiny_decoder(out_channels=6, pred_subdiv=False)
    xyz = torch.unique(torch.randint(0, 4, (20, 3), generator=torch.Generator().manual_seed(0)), dim=0)
    x = SparseTensor(torch.cat([torch.zeros(len(xyz), 1, dtype=torch.long), xyz], 1), torch.randn(len(xyz), 4), 4)
    with torch.no_grad():
        out, subs = shape(x)
        assert out.resolution == 16 and out.feats.shape[1] == 7 and len(subs) == 2 and subs[0].shape == (len(x), 8)
        assert torch.equal(shape.upsample(x, 2), out.coords) and shape.upsample(x, 1).shape[0] == int((subs[0] > 0).sum())
        tex, _ = texture(x, guide_subs=subs)
        assert torch.equal(tex.coords, out.coords) and tex.feats.shape[1] == 6
        with pytest.raises(ValueError):
            texture(x)
    stats = tiny_decoder(latent_mean=[1.0, 2.0, 3.0, 4.0], latent_std=[2.0] * 4)
    z = torch.randn(5, 4)
    assert torch.allclose(stats.normalize(stats.denormalize(z)), z, atol=1e-6) and torch.allclose(stats.denormalize(torch.zeros(1, 4))[0], torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert "latent_mean" not in stats.state_dict()


def test_dual_grid_of_a_sphere_is_closed():
    g = 16
    corner = torch.stack(torch.meshgrid(*[torch.arange(g + 1)] * 3, indexing="ij"), -1).float()
    inside = (corner - g / 2).norm(dim=-1) < 5.3  # (g+1)^3 lattice corners
    cells = torch.stack([inside[i:g + i, j:g + j, k:g + k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], -1)
    coords = (cells.any(-1) & ~cells.all(-1)).nonzero()
    x, y, z = coords.unbind(1)
    # A voxel owns the three edges that meet at its high corner, one along each axis.
    flags = torch.stack([inside[x, y + 1, z + 1] != inside[x + 1, y + 1, z + 1],
                         inside[x + 1, y, z + 1] != inside[x + 1, y + 1, z + 1],
                         inside[x + 1, y + 1, z] != inside[x + 1, y + 1, z + 1]], 1)
    vertices, faces = flexible_dual_grid_to_mesh(coords, torch.full((len(coords), 3), 0.5), flags, torch.ones(len(coords), 1), g)
    mesh = sc.Mesh(vertices, faces)
    assert faces.shape[0] == 2 * int(flags.sum()) and sc.geom.is_watertight(mesh)
    assert vertices.abs().max() < 0.5 and abs(float(vertices.norm(dim=-1).mean()) - 5.3 / g) < 0.03
    v2, f2 = flexible_dual_grid_to_mesh(coords, torch.full((len(coords), 3), 0.5), flags, None, g)
    assert f2.shape == faces.shape and torch.equal(v2, vertices)
    # An edge whose four voxels are not all there gives no quad.
    _, fewer = flexible_dual_grid_to_mesh(coords[1:], torch.full((len(coords) - 1, 3), 0.5), flags[1:], None, g)
    assert fewer.shape[0] < faces.shape[0]


def test_full_pipeline_runs_with_tiny_models():
    torch.manual_seed(0)
    flow = lambda cin, cout, r=32: Trellis2FlowTransformer(resolution=r, in_channels=cin, out_channels=cout, model_channels=48,  # noqa: E731
                                                     cond_channels=24, num_blocks=1, num_heads=4, mlp_ratio=2.0).eval()
    pipe = Trellis2Pipeline(
        processor=Trellis2ImageProcessor(size=32),
        image_encoder=sc.PatchImageEncoder(image_size=32, patch_size=8, dim=24, depth=1, num_heads=4),
        structure_flow=tiny_flow(),
        structure_decoder=Trellis2StructureDecoder(latent_channels=8, channels=(16, 8, 4), num_res_blocks=1, num_res_blocks_middle=1).eval(),
        shape_flow_512=flow(4, 4), shape_flow_1024=flow(4, 4, 64), shape_decoder=tiny_decoder(out_channels=7),
        texture_flow_512=flow(8, 4), texture_flow_1024=flow(8, 4, 64), texture_decoder=tiny_decoder(out_channels=6, pred_subdiv=False),
        sampler=sc.FlowMatchEulerSampler(timestep_scale=1000.0),
    )
    # The tiny encoder is not a transformers model: give the stages their tokens directly.
    cond = torch.randn(1, 6, 24)
    coords, _ = pipe.sample_structure(cond, 8, num_inference_steps=2, generator=torch.Generator().manual_seed(0))
    slat, resolution = pipe.sample_shape(cond, coords, num_inference_steps=2, generator=torch.Generator().manual_seed(0))
    assert resolution == 512 and slat.feats.shape == (coords.shape[0], 4)
    mesh, subs, raw = pipe.decode_shape(slat, 64)
    assert raw.feats.shape[1] == 7 and len(subs) == 2 and mesh.vertices.shape[1] == 3
    tex = pipe.sample_texture(cond, slat, pipe.texture_flow_512, num_inference_steps=2, generator=torch.Generator().manual_seed(0))
    voxel_coords, attrs = pipe.decode_texture(tex, subs)
    assert torch.equal(voxel_coords, raw.coords[:, 1:].cpu()) and attrs.shape == (raw.feats.shape[0], 6)
    cascade, res = pipe.sample_shape(cond, coords, cond, resolution=1024, num_inference_steps=2, generator=torch.Generator().manual_seed(0))
    assert res == 1024 and cascade.feats.shape[1] == 4 and cascade.coords[:, 1:].max() < 64
    # the "1024" type: one sampling with the 1024 model on a finer structure
    single, res = pipe.sample_shape(cond, coords, num_inference_steps=2, generator=torch.Generator().manual_seed(0), flow=pipe.shape_flow_1024)
    assert res == 1024 and single.feats.shape == (coords.shape[0], 4) and single.resolution == 64


def test_call_takes_the_common_settings(monkeypatch):
    """``__call__`` passes steps, guidance and the callback to the samplings, and ``output_type="asset"`` exports."""
    from sculptors.pipelines.trellis2.pipeline_trellis2 import Trellis2Output

    torch.manual_seed(0)
    flow = lambda cin, cout: Trellis2FlowTransformer(resolution=32, in_channels=cin, out_channels=cout, model_channels=48,  # noqa: E731
                                                     cond_channels=24, num_blocks=1, num_heads=4, mlp_ratio=2.0).eval()
    pipe = Trellis2Pipeline(
        processor=Trellis2ImageProcessor(size=32),
        image_encoder=sc.PatchImageEncoder(image_size=32, patch_size=8, dim=24, depth=1, num_heads=4),
        structure_flow=tiny_flow(),
        structure_decoder=Trellis2StructureDecoder(latent_channels=8, channels=(16, 8, 4), num_res_blocks=1, num_res_blocks_middle=1).eval(),
        shape_flow_512=flow(4, 4), shape_decoder=tiny_decoder(out_channels=7),
        texture_flow_512=flow(8, 4), texture_decoder=tiny_decoder(out_channels=6, pred_subdiv=False),
        sampler=sc.FlowMatchEulerSampler(timestep_scale=1000.0),
    )
    cond = torch.randn(1, 6, 24)
    pipe.encode_image = lambda image, size=512, masks=None: cond  # the tiny encoder is not a transformers model
    seen, sample = [], pipe._sample

    def spy(model, latents, cond, coords, num_inference_steps, guidance_scale, *args, **kwargs):
        seen.append((num_inference_steps, guidance_scale))
        return sample(model, latents, cond, coords, num_inference_steps, guidance_scale, *args, **kwargs)

    pipe._sample = spy
    steps = []
    run = lambda **kw: pipe(image=cutout(), pipeline_type="512", generator=torch.Generator().manual_seed(0), **kw)  # noqa: E731
    out = run(num_inference_steps=2, guidance_scale=3.0, callback_on_step_end=lambda p, i, t, d: steps.append(i))
    assert isinstance(out, Trellis2Output) and len(out.voxel_attrs) == 1
    assert seen == [(2, 3.0), (2, 3.0), (2, 1.0)]  # structure, shape, texture: the texture sampling stays unguided
    assert steps == [0, 1] * 3
    seen.clear()
    run()
    assert seen == [(12, 7.5), (12, 7.5), (12, 1.0)]  # nothing passed: the stage defaults

    calls = []
    monkeypatch.setattr(Trellis2Output, "to_asset", lambda self, *a, **kw: calls.append((a, kw)) or "asset")
    out = run(num_inference_steps=2, output_type="asset", face_count=500, texture_size=64)
    assert isinstance(out, sc.AssetOutput) and out.assets == ["asset"]
    assert calls == [((0, 500, 64), {"device": pipe.device})]
    assert run(num_inference_steps=2, output_type="asset", return_dict=False) == (["asset"],)
    with pytest.raises(ValueError, match="output_type"):
        run(output_type="latent")


def test_half_precision_stays_inside_the_torso(tmp_path):
    flow = tiny_flow(torso_dtype="bfloat16")
    coords = torch.stack(torch.meshgrid(*[torch.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)
    x, cond = torch.randn(1, 64, 8), torch.randn(1, 5, 24)
    with torch.no_grad():
        ref = flow(x, torch.tensor(300.0), cond, coords)
        flow.save_pretrained(tmp_path)
        half = Trellis2FlowTransformer.from_pretrained(str(tmp_path), dtype="auto")
        out = half(x, torch.tensor(300.0), cond, coords)
    assert half.torso_dtype == torch.bfloat16 and half.dtype == torch.float32
    assert half.blocks[0].modulation.dtype == half.out_layer.weight.dtype == torch.float32
    assert out.dtype == torch.float32 and (out - ref).norm() / ref.norm() < 0.05
    assert Trellis2FlowTransformer.from_pretrained(str(tmp_path)).torso_dtype == torch.float32
    assert half.cast(torch.float32).torso_dtype == torch.float32

    torch.manual_seed(0)
    dec = Trellis2StructureDecoder(channels=(16, 8, 4)).eval()
    latents = torch.randn(1, 8, 4, 4, 4)
    with torch.no_grad():
        ref = dec(latents)
        out = dec.cast(torch.float16)(latents)
    assert dec.torso_dtype == torch.float16 and dec.input_layer.weight.dtype == dec.out_layer[2].weight.dtype == torch.float32
    assert out.dtype == torch.float32 and (out - ref).norm() / ref.norm() < 0.05


def test_output_to_asset_bakes_the_voxels():
    from sculptors.geom import sample_voxels
    from sculptors.pipelines.trellis2.pipeline_trellis2 import Trellis2Output
    from sculptors.testing import sphere_mesh

    mesh, r = sphere_mesh(64, radius=0.35), 64
    grid = torch.stack(torch.meshgrid(*[torch.arange(r)] * 3, indexing="ij"), -1).reshape(-1, 3)
    centre = (grid + 0.5) / r - 0.5
    shell = (centre.norm(dim=1) - 0.35).abs() < 1.2 / r  # voxels near the surface only, as the decoder gives

    def colour(p):  # smooth, in [0, 1], 6 channels
        return torch.cat([p + 0.5, (p + 0.5).flip(1)], 1)

    out = Trellis2Output([mesh], [grid[shell]], [colour(centre[shell])], [r])
    asset = out.to_asset(face_count=1500, texture_size=128, uv_method="per_triangle")
    assert asset.mesh.num_faces <= 1500 and asset.mesh.uvs is not None
    assert asset.material.base_color.shape == (128, 128, 3) and asset.material.roughness.shape == (128, 128, 1)
    # y-up: the model's z axis became y
    assert torch.allclose(asset.mesh.vertices.norm(dim=1), torch.full((asset.mesh.num_vertices,), 0.35), atol=0.02)
    # the texture at a vertex's UV holds the colour of that vertex's position (back in the model's frame)
    v = asset.mesh.vertices
    model = torch.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
    centroid_uv = asset.mesh.uvs[asset.mesh.faces].mean(1)
    texel = (centroid_uv * 128).long().clamp(0, 127)
    baked = asset.material.base_color[texel[:, 1], texel[:, 0]]
    expected = colour(model[asset.mesh.faces].mean(1))[:, :3]
    assert (baked - expected).abs().mean() < 0.02
    assert sc.export_to_glb(asset)[:4] == b"glTF"
    # points away from every voxel fall back to the nearest one
    values, found = sample_voxels(grid[shell], colour(centre[shell]), r, torch.tensor([[0.0, 0.0, 0.0], [0.35, 0.0, 0.0]]))
    assert found.tolist() == [False, True] and torch.isfinite(values).all() and abs(float(values[1, 0]) - 0.85) < 0.02

    without = Trellis2Output([mesh], [], [], [r]).to_asset(face_count=1500)
    assert without.material is None and without.mesh.uvs is None
