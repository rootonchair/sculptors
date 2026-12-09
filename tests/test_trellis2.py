"""TRELLIS.2 with tiny configurations and random weights."""

import numpy as np
import PIL.Image
import pytest
import torch

import sculptors as sc
import sculptors.testing as st
import sculptors.testing
from sculptors.models.transformers.transformer_trellis2 import Trellis2FlowTransformer, rope_phases
from sculptors.models.autoencoders.autoencoder_trellis2 import Trellis2StructureDecoder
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
        out = model(x, torch.tensor(300.0), cond, coords).sample
        assert out.shape == (2, 64, 8)
        perm = torch.randperm(64)  # tokens are a set: moving a token with its coordinate moves its output
        assert torch.allclose(model(x[:, perm], torch.tensor(300.0), cond, coords[perm]).sample, out[:, perm], atol=1e-5)
        assert not torch.allclose(model(x, torch.tensor(300.0), cond, coords.flip(0)).sample, out, atol=1e-3)
        assert not torch.allclose(model(x, torch.tensor(900.0), cond, coords).sample, out, atol=1e-3)


def test_rope_depends_on_relative_position_only():
    torch.manual_seed(0)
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
        assert decoder(torch.randn(1, 8, 4, 4, 4)).sample.shape == (1, 1, 16, 16, 16)


def test_processor_crops_to_the_object_on_black():
    proc = Trellis2ImageProcessor(size=32)
    prepared = np.asarray(proc.prepare(cutout()))
    assert prepared.shape == (48, 48, 3)  # square around the 50 x 30 object: twice half of its longer side minus one
    assert (prepared[:, :9] == 0).all() and (prepared[:, 40:] == 0).all() and prepared[:, 12:38].any()
    out = proc(images=[cutout(), cutout()], size=64)
    assert out.pixel_values.shape == (2, 3, 64, 64) and proc(images=cutout()).pixel_values.shape == (1, 3, 32, 32)
    assert out.images.shape == (2, 3, 64, 64) and float(out.images.min()) >= 0 and float(out.images.max()) <= 1  # the image in [0, 1]
    with st.CaptureLogger() as logs:
        proc(images=cutout().convert("RGB"))
    assert "no usable alpha" in logs.out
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


def test_scheduler_shift_override():
    scheduler = sc.FlowMatchEulerScheduler(shift=1.0, timestep_scale=1000.0)
    scheduler.set_timesteps(12, shift=3.0)
    assert abs(float(scheduler.sigmas[8]) - 0.6) < 1e-6 and float(scheduler.timesteps[0]) == 1000.0
    scheduler.set_timesteps(12)
    assert abs(float(scheduler.sigmas[8]) - 1 / 3) < 1e-6


def test_structure_stage_runs_and_is_reproducible():
    torch.manual_seed(0)
    pipe = Trellis2Pipeline(
        image_processor=Trellis2ImageProcessor(size=32),
        image_encoder=sculptors.testing.PatchImageEncoder(image_size=32, patch_size=8, dim=24, depth=1, num_heads=4),
        structure_transformer=tiny_flow(),
        structure_decoder=Trellis2StructureDecoder(latent_channels=8, channels=(16, 8, 4), num_res_blocks=1, num_res_blocks_middle=1).eval(),
        scheduler=sc.FlowMatchEulerScheduler(timestep_scale=1000.0),
    )
    cond = torch.randn(1, 6, 24)
    steps = []
    coords, latents = pipe.sample_structure(cond, resolution=8, num_inference_steps=3, generator=torch.Generator().manual_seed(1),
                                            callback_on_step_end=lambda p, stage, i, t, kw: steps.append((stage, i)))
    again, _ = pipe.sample_structure(cond, resolution=8, num_inference_steps=3, generator=torch.Generator().manual_seed(1))
    assert steps == [("structure", i) for i in range(3)] and latents.shape == (1, 8, 4, 4, 4)
    assert coords.shape[1] == 3 and coords.max() < 8 and torch.equal(coords, again)
    fine, _ = pipe.sample_structure(cond, resolution=16, num_inference_steps=3, generator=torch.Generator().manual_seed(1))
    assert {tuple(c) for c in (fine // 2).tolist()} == {tuple(c) for c in coords.tolist()}  # coarse = any fine voxel occupied


# -- stages 2 and 3 -------------------------------------------------------------
from sculptors.geom.dual_grid import flexible_dual_grid_to_mesh  # noqa: E402
from sculptors.models.autoencoders.autoencoder_trellis2 import Trellis2SparseDecoder, channel_to_space  # noqa: E402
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
        image_processor=Trellis2ImageProcessor(size=32),
        image_encoder=sculptors.testing.PatchImageEncoder(image_size=32, patch_size=8, dim=24, depth=1, num_heads=4),
        structure_transformer=tiny_flow(),
        structure_decoder=Trellis2StructureDecoder(latent_channels=8, channels=(16, 8, 4), num_res_blocks=1, num_res_blocks_middle=1).eval(),
        shape_transformer_512=flow(4, 4), shape_transformer_1024=flow(4, 4, 64), shape_decoder=tiny_decoder(out_channels=7),
        texture_transformer_512=flow(8, 4), texture_transformer_1024=flow(8, 4, 64), texture_decoder=tiny_decoder(out_channels=6, pred_subdiv=False),
        scheduler=sc.FlowMatchEulerScheduler(timestep_scale=1000.0),
    )
    # The tiny encoder is not a transformers model: give the stages their tokens directly.
    cond = torch.randn(1, 6, 24)
    coords, _ = pipe.sample_structure(cond, 8, num_inference_steps=2, generator=torch.Generator().manual_seed(0))
    slat, resolution = pipe.sample_shape(cond, coords, num_inference_steps=2, generator=torch.Generator().manual_seed(0))
    assert resolution == 512 and slat.feats.shape == (coords.shape[0], 4)
    mesh, subs, raw = pipe.decode_shape(slat, 64)
    assert raw.feats.shape[1] == 7 and len(subs) == 2 and mesh.vertices.shape[1] == 3
    tex = pipe.sample_texture(cond, slat, pipe.texture_transformer_512, num_inference_steps=2, generator=torch.Generator().manual_seed(0))
    voxel_coords, attrs = pipe.decode_texture(tex, subs)
    assert torch.equal(voxel_coords, raw.coords[:, 1:].cpu()) and attrs.shape == (raw.feats.shape[0], 6)
    cascade, res = pipe.sample_shape(cond, coords, cond, resolution=1024, num_inference_steps=2, generator=torch.Generator().manual_seed(0))
    assert res == 1024 and cascade.feats.shape[1] == 4 and cascade.coords[:, 1:].max() < 64
    # the "1024" type: one sampling with the 1024 model on a finer structure
    single, res = pipe.sample_shape(cond, coords, num_inference_steps=2, generator=torch.Generator().manual_seed(0), flow=pipe.shape_transformer_1024)
    assert res == 1024 and single.feats.shape == (coords.shape[0], 4) and single.resolution == 64


def test_call_follows_the_image_to_3d_contract(monkeypatch):
    """``__call__`` passes steps, guidance, noise and the callback to the samplings by stage, takes a list of
    images, and returns finished meshes unless asked for the raw output or the latents."""
    from sculptors.pipelines.trellis2.pipeline_trellis2 import Trellis2Output

    torch.manual_seed(0)
    flow = lambda cin, cout: Trellis2FlowTransformer(resolution=32, in_channels=cin, out_channels=cout, model_channels=48,  # noqa: E731
                                                     cond_channels=24, num_blocks=1, num_heads=4, mlp_ratio=2.0).eval()
    pipe = Trellis2Pipeline(
        image_processor=Trellis2ImageProcessor(size=32),
        image_encoder=sculptors.testing.PatchImageEncoder(image_size=32, patch_size=8, dim=24, depth=1, num_heads=4),
        structure_transformer=tiny_flow(),
        structure_decoder=Trellis2StructureDecoder(latent_channels=8, channels=(16, 8, 4), num_res_blocks=1, num_res_blocks_middle=1).eval(),
        shape_transformer_512=flow(4, 4), shape_decoder=tiny_decoder(out_channels=7),
        texture_transformer_512=flow(8, 4), texture_decoder=tiny_decoder(out_channels=6, pred_subdiv=False),
        scheduler=sc.FlowMatchEulerScheduler(timestep_scale=1000.0),
    )
    cond = torch.randn(1, 6, 24)
    pipe.encode_image = lambda image, size=512, masks=None: cond  # the tiny encoder is not a transformers model
    seen, sample = [], pipe._sample

    def spy(model, latents, cond, coords, num_inference_steps, guidance_scale, *args, **kwargs):
        seen.append((kwargs["stage"], num_inference_steps, guidance_scale))
        return sample(model, latents, cond, coords, num_inference_steps, guidance_scale, *args, **kwargs)

    pipe._sample = spy
    steps = []
    run = lambda **kw: pipe(image=cutout(), pipeline_type="512", output_type="raw",  # noqa: E731
                            generator=torch.Generator().manual_seed(0), **kw)
    out = run(num_inference_steps=2, guidance_scale=3.0, callback_on_step_end=lambda p, stage, i, t, d: steps.append((stage, i)))
    assert isinstance(out, Trellis2Output) and out.meshes is None and out.latents is None
    assert len(out.raw_meshes) == len(out.voxel_attrs) == 1 and out.resolutions == [512]
    # one number: every sampling's steps, and the guidance of the geometry samplings only
    assert seen == [("structure", 2, 3.0), ("shape", 2, 3.0), ("texture", 2, 1.0)]
    assert steps == [(stage, i) for stage in ("structure", "shape", "texture") for i in range(2)]
    seen.clear()
    run()
    assert seen == [("structure", 12, 7.5), ("shape", 12, 7.5), ("texture", 12, 1.0)]  # nothing passed: the stage defaults
    seen.clear()
    run(num_inference_steps={"shape": 3}, guidance_scale={"texture": 2.0})
    assert seen == [("structure", 12, 7.5), ("shape", 3, 7.5), ("texture", 12, 2.0)]  # a dict names stages
    with pytest.raises(ValueError, match="unknown stage"):
        run(num_inference_steps={"decoder": 3})
    with pytest.raises(ValueError, match='no "shape_hr"'):
        run(num_inference_steps={"shape_hr": 3})

    # the same noise gives the same result, whatever the generator
    noise = {"structure": torch.randn(1, 8, 4, 4, 4, generator=torch.Generator().manual_seed(1))}
    a = pipe(image=cutout(), pipeline_type="512", output_type="latent", num_inference_steps=2, latents=noise, texture=False)
    b = pipe(image=cutout(), pipeline_type="512", output_type="latent", num_inference_steps=2, latents=noise["structure"],
             texture=False, generator=torch.Generator().manual_seed(5))
    assert a.raw_meshes is None and a.latents[0]["texture"] is None
    assert torch.equal(a.latents[0]["shape"].coords, b.latents[0]["shape"].coords)

    # a list of images is generated one after another; one generator per image is accepted
    two = pipe(image=[cutout(), cutout()], pipeline_type="512", output_type="raw", num_inference_steps=2, texture=False,
               generator=[torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)])
    assert len(two.raw_meshes) == 2 and two.voxel_attrs == [] and torch.equal(two.raw_meshes[0].vertices, two.raw_meshes[1].vertices)
    with pytest.raises(ValueError, match="single image"):
        pipe(image=[cutout(), cutout()], latents=noise)

    # the default result is the finished mesh of every image
    calls = []
    real = type(pipe.mesh_processor).postprocess

    def finish(self, shape, *a, **kw):  # the meshing of the dual grid runs; the finishing is recorded
        return real(self, shape, *a, **kw) if kw.get("output_type") == "raw" else calls.append(kw) or "finished"

    monkeypatch.setattr(type(pipe.mesh_processor), "postprocess", finish)
    out = pipe(image=cutout(), pipeline_type="512", num_inference_steps=2, generator=torch.Generator().manual_seed(0))
    assert isinstance(out, Trellis2Output) and out.meshes == ["finished"] and out.raw_meshes is None
    assert calls == [{"output_type": "mesh", "face_count": None, "texture_size": 4096, "device": pipe.device,
                      "metadata": pipe.provenance()}]  # no face_count: the processor's default, the original's 1,000,000
    assert calls[0]["metadata"]["pipeline"] == "Trellis2Pipeline" and "sculptors_version" in calls[0]["metadata"]
    out = pipe(image=cutout(), pipeline_type="512", num_inference_steps=2, face_count=500, texture_size=64, return_dict=False)
    assert out[0] == ["finished"] and (calls[-1]["face_count"], calls[-1]["texture_size"]) == (500, 64)
    with pytest.raises(ValueError, match="output_type"):
        pipe(image=cutout(), pipeline_type="512", output_type="asset")


def test_half_precision_stays_inside_the_torso(tmp_path):
    flow = tiny_flow(torso_dtype="bfloat16")
    coords = torch.stack(torch.meshgrid(*[torch.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)
    x, cond = torch.randn(1, 64, 8), torch.randn(1, 5, 24)
    with torch.no_grad():
        ref = flow(x, torch.tensor(300.0), cond, coords).sample
        flow.save_pretrained(tmp_path)
        half = Trellis2FlowTransformer.from_pretrained(str(tmp_path))  # "auto" is the default: the recorded precision
        out = half(x, torch.tensor(300.0), cond, coords).sample
    assert half.torso_dtype == torch.bfloat16 and half.dtype == torch.float32
    assert half.blocks[0].modulation.dtype == half.out_layer.weight.dtype == torch.float32
    assert out.dtype == torch.float32 and (out - ref).norm() / ref.norm() < 0.05
    assert Trellis2FlowTransformer.from_pretrained(str(tmp_path), dtype=None).torso_dtype == torch.float32
    assert Trellis2FlowTransformer.from_pretrained(str(tmp_path), dtype=torch.float32).torso_dtype == torch.float32
    assert half.cast(torch.float32).torso_dtype == torch.float32

    torch.manual_seed(0)
    dec = Trellis2StructureDecoder(channels=(16, 8, 4)).eval()
    latents = torch.randn(1, 8, 4, 4, 4)
    with torch.no_grad():
        ref = dec(latents).sample
        out = dec.cast(torch.float16)(latents).sample
    assert dec.torso_dtype == torch.float16 and dec.input_layer.weight.dtype == dec.out_layer[2].weight.dtype == torch.float32
    assert out.dtype == torch.float32 and (out - ref).norm() / ref.norm() < 0.05


def test_postprocess_bakes_the_voxels():
    from sculptors.geom import sample_voxels
    from sculptors.testing import sphere_mesh

    mesh, r = sphere_mesh(64, radius=0.35), 64
    grid = torch.stack(torch.meshgrid(*[torch.arange(r)] * 3, indexing="ij"), -1).reshape(-1, 3)
    centre = (grid + 0.5) / r - 0.5
    shell = (centre.norm(dim=1) - 0.35).abs() < 1.2 / r  # voxels near the surface only, as the decoder gives

    def colour(p):  # smooth, in [0, 1], 6 channels
        return torch.cat([p + 0.5, (p + 0.5).flip(1)], 1)

    proc = sc.Trellis2MeshProcessor()
    # the defaults are the settings of the original's export
    assert proc.config.face_count == 1_000_000 and proc.config.texture_size == 4096 and proc.config.project == 0.0
    proc = sc.Trellis2MeshProcessor(remesh_resolution=64)  # the same steps; remeshing at the default 512 takes 15 s
    raw = (mesh, grid[shell], colour(centre[shell]), r)
    result = proc.postprocess(*raw, face_count=1500, texture_size=128, uv_method="per_triangle", metadata={"pipeline": "Trellis2Pipeline"})
    assert result.num_faces <= 1500 and result.uvs is not None and result.metadata == {"pipeline": "Trellis2Pipeline", "resolution": r}
    assert result.material.base_color.shape == (128, 128, 3) and result.material.roughness.shape == (128, 128, 1)
    # the common frame: twice the model's size, so the sphere of radius 0.35 has radius 0.7
    assert torch.allclose(result.vertices.norm(dim=1), torch.full((result.num_vertices,), 0.7), atol=0.04)
    # the texture at a vertex's UV holds the colour of that vertex's position (back in the model's frame:
    # half the size, and the model's z axis is the result's y)
    v = result.vertices / 2
    model = torch.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
    centroid_uv = result.uvs[result.faces].mean(1)
    texel = (centroid_uv * 128).long().clamp(0, 127)
    baked = result.material.base_color[texel[:, 1], texel[:, 0]]
    expected = colour(model[result.faces].mean(1))[:, :3]
    assert (baked - expected).abs().mean() < 0.02
    assert sc.export_to_glb(result)[:4] == b"glTF"
    kept = proc.postprocess(*raw, face_count=1500, texture_size=32, uv_method="per_triangle", common_frame=False)
    assert torch.allclose(kept.vertices.norm(dim=1), torch.full((kept.num_vertices,), 0.35), atol=0.02)  # the model's frame
    # points away from every voxel fall back to the nearest one
    values, found = sample_voxels(grid[shell], colour(centre[shell]), r, torch.tensor([[0.0, 0.0, 0.0], [0.35, 0.0, 0.0]]))
    assert found.tolist() == [False, True] and torch.isfinite(values).all() and abs(float(values[1, 0]) - 0.85) < 0.02

    without = proc.postprocess(mesh, face_count=1500)
    assert without.material is None and without.uvs is None
    assert proc.postprocess(mesh, output_type="raw") is mesh  # a mesh that is raw already is returned as it is
    with pytest.raises(ValueError, match="output_type"):
        proc.postprocess(mesh, output_type="sdf")
    assert isinstance(proc, sc.DualGridMeshProcessor) and isinstance(proc, sc.MeshProcessor)
    # Pixal3D's frame is y up with the camera on +z: its results are turned half a turn about the vertical axis
    turned = sc.Pixal3DMeshProcessor().postprocess(mesh, face_count=1500, remesh=None)
    plain = proc.postprocess(mesh, face_count=1500, remesh=None, common_frame=False)
    assert torch.allclose(turned.vertices, 2 * plain.vertices * torch.tensor([-1.0, 1.0, -1.0]), atol=1e-6)
