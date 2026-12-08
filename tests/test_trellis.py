"""TRELLIS (text to 3D) with tiny configurations and random weights: the models, FlexiCubes, the processor, the pipeline."""

import pytest
import torch

import sculptors as sc
import sculptors.testing as st
from convert_trellis_text_to_sculptors import _model_config
from sculptors.geom.flexicubes import CUBE_CORNERS, sparse_flexicubes_to_mesh, split_features
from sculptors.models.transformers.transformer_trellis import absolute_position_embedding, downsample_mean
from sculptors.raster import bake_reference_attribute

STEPS = dict(num_inference_steps=2)
SMALL = dict(texture_size=64, face_count=500)


@pytest.fixture(scope="module")
def pipe():
    return st.tiny_trellis_text_pipeline()


def sphere_features(resolution=24, radius=0.3, band=1.5):
    """FlexiCubes features of a solid sphere: exact corner distances, no deformation. The voxels fill the ball:
    a corner of no voxel counts as outside, so a hollow band of voxels would also have a surface on its inner side."""
    g = torch.arange(resolution)
    grid = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    centre = (grid + 0.5) / resolution - 0.5
    coords = grid[centre.norm(dim=-1) - radius < band / resolution]
    corners = (coords[:, None] + torch.tensor(CUBE_CORNERS)[None]) / resolution - 0.5
    return coords, corners.norm(dim=-1) - radius, corners


def test_position_embedding_and_pooling():
    emb = absolute_position_embedding(torch.tensor([[0, 0, 0], [1, 2, 3]]), 50)
    assert emb.shape == (2, 50) and torch.all(emb[:, 48:] == 0)  # 6 * 8 values, zero-padded
    assert torch.allclose(emb[0, :48].reshape(3, 2, 8)[:, 0], torch.zeros(3, 8)) and torch.allclose(emb[0, :48].reshape(3, 2, 8)[:, 1], torch.ones(3, 8))
    x = sc.SparseTensor(torch.tensor([[0, 0, 0, 0], [0, 1, 1, 1], [0, 2, 0, 0]]), torch.tensor([[2.0], [4.0], [9.0]]), 4)
    pooled, parent = downsample_mean(x)
    # the mean counts the zero the original starts from: (2 + 4) / 3 and 9 / 2
    assert pooled.resolution == 2 and torch.allclose(pooled.feats[parent][:, 0], torch.tensor([2.0, 2.0, 4.5]))


def test_structure_flow_shapes_and_patches():
    cond = torch.randn(2, 5, 16)
    for patch in (1, 2):
        model = sc.TrellisStructureFlowTransformer(resolution=4, model_channels=48, cond_channels=16, num_blocks=1, num_heads=4,
                                                   patch_size=patch).eval()
        assert model.pos_emb.shape == ((4 // patch) ** 3, 48) and "pos_emb" in model.state_dict()
        out = model(torch.randn(2, 8, 4, 4, 4), torch.tensor([500.0, 20.0]), cond)
        assert isinstance(out, sc.TransformerOutput) and out.sample.shape == (2, 8, 4, 4, 4)


def test_latent_flow_treats_samples_independently_and_keeps_the_voxels():
    torch.manual_seed(0)
    model = sc.TrellisLatentFlowTransformer(resolution=8, model_channels=48, cond_channels=16, num_blocks=2, num_heads=4,
                                            io_block_channels=(24,)).eval()
    assert len(model.input_blocks) == 3 and len(model.out_blocks) == 3
    coords = (torch.rand(2, 8, 8, 8) < 0.2).nonzero().int()
    x, cond, t = sc.SparseTensor(coords, torch.randn(len(coords), 8), 8), torch.randn(2, 5, 16), torch.tensor([500.0, 100.0])
    with torch.no_grad():
        out = model(x, t, cond).sample
        first = coords[:, 0] == 0
        alone = model(sc.SparseTensor(coords[first], x.feats[first], 8, 1), t[:1], cond[:1], return_dict=False)[0]
    assert torch.equal(out.coords, coords) and out.feats.shape == (len(coords), 8)
    assert torch.allclose(alone.feats, out.feats[first], atol=1e-5)
    with pytest.raises(ValueError, match="io_block_channels"):
        sc.TrellisLatentFlowTransformer(patch_size=4, io_block_channels=(24,))


def test_half_precision_reaches_the_blocks_only():
    flow = sc.TrellisLatentFlowTransformer(resolution=8, model_channels=48, cond_channels=16, num_blocks=1, num_heads=4,
                                           io_block_channels=(24,)).cast(torch.float16)
    state = flow.state_dict()
    assert flow.torso_dtype == torch.float16 and flow.dtype == torch.float32
    assert state["input_blocks.0.conv1.conv.weight"].dtype == state["blocks.0.self_attn.to_qkv.weight"].dtype == torch.float16
    for name in ("input_layer.weight", "out_layer.weight", "t_embedder.mlp.0.weight", "blocks.0.norm2.weight", "input_blocks.0.norm1.weight",
                 "blocks.0.self_attn.q_rms_norm.gamma"):
        assert state[name].dtype == torch.float32, name
    decoder = sc.TrellisMeshDecoder(resolution=8, model_channels=256, num_blocks=1, num_heads=4, window_size=4).cast(torch.float16)
    state = decoder.state_dict()
    assert state["upsample.0.out_layers.0.conv.weight"].dtype == state["upsample.0.skip_connection.conv.weight"].dtype == torch.float16
    assert state["upsample.0.act_layers.0.weight"].dtype == state["out_layer.weight"].dtype == torch.float32


def test_mesh_decoder_outputs_flexicubes_features_four_times_finer():
    torch.manual_seed(0)
    decoder = sc.TrellisMeshDecoder(resolution=8, model_channels=256, num_blocks=2, num_heads=4, window_size=4,
                                    latent_mean=[1.0] * 8, latent_std=[2.0] * 8).eval()
    assert decoder.out_channels == 101 and sc.TrellisMeshDecoder(use_color=False).out_channels == 53
    assert [block.shift for block in decoder.blocks] == [0, 2]  # every other block shifts its windows by half
    assert torch.equal(decoder.denormalize(torch.ones(3, 8)), torch.full((3, 8), 3.0))
    coords = (torch.rand(1, 8, 8, 8) < 0.2).nonzero().int()
    with torch.no_grad():
        out = decoder(sc.SparseTensor(coords, torch.randn(len(coords), 8), 8, 1)).sample
    assert out.resolution == 32 and out.feats.shape == (len(coords) * 64, 101)
    parts = split_features(out.feats)
    assert {k: tuple(v.shape[1:]) for k, v in parts.items()} == {"sdf": (8, 1), "deform": (8, 3), "weights": (21,), "color": (8, 6)}
    assert set(split_features(out.feats[:, :53])) == {"sdf", "deform", "weights"}
    with pytest.raises(ValueError, match="feature channels"):
        split_features(out.feats[:, :60])


def test_flexicubes_extracts_a_closed_sphere_with_its_colours():
    coords, sdf, corners = sphere_features()
    n = len(coords)
    color = torch.logit((corners + 0.5).clamp(0.01, 0.99))  # the colour of a corner is its position
    vertices, faces, colors = sparse_flexicubes_to_mesh(coords, sdf, torch.zeros(n, 8, 3), torch.zeros(n, 21), color, 24)
    mesh = sc.Mesh(vertices, faces)
    assert sc.geom.is_watertight(mesh) and (vertices.norm(dim=-1) - 0.3).abs().max() < 0.02
    assert (colors - (vertices + 0.5)).abs().max() < 0.03
    normals = mesh.face_normals()  # faces look outwards, towards the positive side of the field
    assert ((normals * vertices[faces].mean(1)).sum(-1) > 0).all()
    # the order of the voxels does not matter, and no surface gives an empty mesh
    perm = torch.randperm(n)
    again = sparse_flexicubes_to_mesh(coords[perm], sdf[perm], torch.zeros(n, 8, 3), torch.zeros(n, 21), color[perm], 24)
    assert torch.equal(again[1], faces) and torch.allclose(again[0], vertices, atol=1e-6)
    empty = sparse_flexicubes_to_mesh(coords, sdf.abs() + 1, torch.zeros(n, 8, 3), torch.zeros(n, 21), color, 24)
    assert empty[0].shape == (0, 3) and empty[1].shape == (0, 3) and empty[2].shape == (0, 3)


def test_processor_finishes_a_raw_mesh_and_bakes_its_colours():
    coords, sdf, corners = sphere_features()
    n = len(coords)
    feats = torch.cat([sdf + 1 / 24, torch.zeros(n, 24), torch.zeros(n, 21),  # the processor shifts the field in by a cell
                       torch.cat([torch.logit((corners + 0.5).clamp(0.01, 0.99)), torch.zeros(n, 8, 3)], -1).flatten(1)], 1)
    decoded = sc.SparseTensor(torch.cat([torch.zeros(n, 1, dtype=torch.long), coords], 1), feats, 24, 1)
    processor = sc.TrellisMeshProcessor()
    assert isinstance(processor, sc.FlexiCubesMeshProcessor) and processor.config.texture_size == 1024
    assert processor.config.face_count is None and processor.config.simplify_ratio == 0.95  # the original removes 95% of the faces
    raw = processor.postprocess(decoded, output_type="raw")
    assert set(raw.vertex_attrs) == {"color", "normal_map"} and (raw.vertices.norm(dim=-1) - 0.3).abs().max() < 0.02
    mesh = processor.postprocess(raw, face_count=800, texture_size=128)
    assert mesh.num_faces <= 800 and mesh.uvs is not None and mesh.material.base_color.shape == (128, 128, 3)
    assert float(mesh.vertices.abs().max()) <= 1.0 and abs(float(mesh.vertices.norm(dim=-1).mean()) - 0.6) < 0.03  # scaled by two
    # y up: the raw mesh's +z is the finished mesh's +y
    assert torch.allclose(processor.to_common_frame(torch.tensor([[1.0, 2.0, 3.0]])), torch.tensor([[1.0, 3.0, -2.0]]))
    by_ratio = processor.postprocess(raw, texture=False)  # no face_count: 5% of the raw mesh's faces
    assert abs(by_ratio.num_faces - 0.05 * raw.num_faces) < 0.01 * raw.num_faces
    assert sc.TrellisMeshProcessor(face_count=600).postprocess(raw, texture=False).num_faces <= 620  # a fixed default, when configured
    plain = processor.postprocess(raw, face_count=800, texture=False, common_frame=False)
    assert plain.material is None and plain.uvs is None and float(plain.vertices.abs().max()) < 0.5
    with pytest.raises(ValueError, match="output_type"):
        processor.postprocess(raw, output_type="sdf")
    # the baked texture holds the reference's colours: here the position, so red grows with x
    simple = sc.geom.uv_unwrap(sc.geom.decimate(sc.Mesh(raw.vertices, raw.faces), 400))
    tex, hit = bake_reference_attribute(simple, raw, raw.vertex_attrs["color"], 64, dilate=0)
    from sculptors.raster import interpolate, rasterize

    ndc = torch.cat([simple.uvs * 2 - 1, torch.zeros_like(simple.uvs[:, :1])], 1)
    face_idx, bary, _ = rasterize(ndc, simple.faces, 64, 64)
    position = interpolate(simple.vertices, simple.faces, face_idx, bary)
    assert (tex[hit] - (position[hit] + 0.5)).abs().mean() < 0.02


def test_pipeline_call(pipe, tmp_path):
    run = lambda **kw: pipe(prompt=kw.pop("prompt", "a small chair"), **{**STEPS, **SMALL, **kw})  # noqa: E731
    out = run(generator=torch.Generator().manual_seed(0))
    assert isinstance(out, sc.TextTo3DOutput) and out.latents is None and out.raw_meshes is None and len(out.meshes) == 1
    mesh = out.meshes[0]
    assert mesh.device.type == "cpu" and float(mesh.vertices.abs().max()) <= 1.0 and mesh.material.base_color.shape == (64, 64, 3)
    assert mesh.metadata["pipeline"] == "TrellisTextTo3DPipeline" and mesh.metadata["prompt"] == "a small chair"
    assert sc.export_to_glb(mesh, str(tmp_path / "m.glb"))
    again = run(generator=torch.Generator().manual_seed(0)).meshes[0]
    assert torch.equal(mesh.vertices, again.vertices) and torch.equal(mesh.faces, again.faces)
    # the prompt matters, a list gives one mesh per prompt, and a tuple has the meshes first
    other = run(prompt="something else entirely", generator=torch.Generator().manual_seed(0), output_type="latent").latents[0]
    same = run(generator=torch.Generator().manual_seed(0), output_type="latent").latents[0]
    assert not (other.coords.shape == same.coords.shape and torch.equal(other.feats, same.feats))
    two = run(prompt=["a", "b c"], generator=[torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)])
    assert len(two.meshes) == 2
    assert torch.equal(run(generator=torch.Generator().manual_seed(0), return_dict=False)[0][0].vertices, mesh.vertices)
    # output types
    raw = run(generator=torch.Generator().manual_seed(0), output_type="raw")
    assert raw.meshes is None and raw.latents is None and "color" in raw.raw_meshes[0].vertex_attrs
    finished = pipe.mesh_processor.postprocess(raw.raw_meshes[0], **SMALL)
    assert torch.equal(finished.faces, mesh.faces)
    assert isinstance(same, sc.SparseTensor) and same.resolution == 8 and same.feats.shape[1] == 8
    assert run(generator=torch.Generator().manual_seed(0), texture=False).meshes[0].material is None
    with pytest.raises(ValueError, match="output_type"):
        run(output_type="nope")


def test_pipeline_noise_guidance_and_callback(pipe):
    r, channels = pipe.structure_transformer.resolution, pipe.structure_transformer.in_channels
    noise = torch.randn(1, channels, r, r, r, generator=torch.Generator().manual_seed(3))
    a = pipe(prompt="x", latents=noise, generator=torch.Generator().manual_seed(1), output_type="latent", **STEPS).latents[0]
    b = pipe(prompt="x", latents={"structure": noise}, generator=torch.Generator().manual_seed(2), output_type="latent", **STEPS).latents[0]
    assert torch.equal(a.coords, b.coords) and not torch.equal(a.feats, b.feats)
    both = {"structure": noise, "latent": torch.zeros(len(a.coords), channels)}
    c = pipe(prompt="x", latents=both, generator=torch.Generator().manual_seed(1), output_type="latent", **STEPS).latents[0]
    d = pipe(prompt="x", latents=both, generator=torch.Generator().manual_seed(2), output_type="latent", **STEPS).latents[0]
    assert torch.equal(c.feats, d.feats)
    with pytest.raises(ValueError, match="single prompt"):
        pipe(prompt=["x", "y"], latents=noise, **STEPS)
    with pytest.raises(ValueError, match="stage"):
        pipe(prompt="x", num_inference_steps={"texture": 2})

    # guidance: two model calls per step inside the interval, one outside it or with a scale of 1
    calls = []
    hook = pipe.structure_transformer.register_forward_hook(lambda *args: calls.append(1))
    try:
        cond, negative = pipe.encode_prompt("x"), pipe.encode_prompt("")
        assert cond.shape == negative.shape == (1, 8, 16)
        for scale, interval, expected in ((8.5, (0.0, 1.0), 8), (1.0, (0.0, 1.0), 4), (8.5, (2.0, 3.0), 4), (8.5, (0.5, 0.95), 7)):
            calls.clear()
            pipe.sample_structure(cond, negative, num_inference_steps=4, guidance_scale=scale, guidance_interval=interval, latents=noise)
            assert len(calls) == expected, (scale, interval)  # with shift 3 the noise levels are 1, 0.9, 0.75, 0.5
    finally:
        hook.remove()

    seen = []
    pipe(prompt="x", latents=noise, output_type="latent", num_inference_steps={"structure": 3, "latent": 2},
         callback_on_step_end=lambda p, stage, step, t, data: seen.append((stage, step, type(data["latents"]).__name__)))
    assert seen == [("structure", 0, "Tensor"), ("structure", 1, "Tensor"), ("structure", 2, "Tensor"),
                    ("latent", 0, "SparseTensor"), ("latent", 1, "SparseTensor")]


def test_pipeline_saves_and_loads_with_its_text_components(pipe, tmp_path):
    pipe.save_pretrained(tmp_path)
    loaded = sc.Pipeline.from_pretrained(tmp_path)
    assert type(loaded) is sc.TrellisTextTo3DPipeline and type(loaded.tokenizer) is st.HashTokenizer
    assert loaded.config.tokenizer == ["sculptors", "HashTokenizer"] and isinstance(loaded.mesh_processor, sc.TrellisMeshProcessor)
    kw = dict(prompt="a small chair", generator=None, output_type="latent", **STEPS)
    noise = torch.randn(1, 8, 2, 2, 2, generator=torch.Generator().manual_seed(0))
    a, b = pipe(**kw, latents=noise).latents[0], loaded(**kw, latents=noise).latents[0]
    assert torch.equal(a.coords, b.coords)


def test_converter_maps_the_original_configs():
    structure = dict(resolution=16, in_channels=8, out_channels=8, model_channels=1280, cond_channels=768, num_blocks=28, num_heads=16,
                     mlp_ratio=4, patch_size=1, pe_mode="ape", qk_rms_norm=True, qk_rms_norm_cross=True, use_fp16=True)
    config = _model_config(sc.TrellisStructureFlowTransformer, "TrellisStructureFlowTransformer", structure, None)
    assert config["torso_dtype"] == "float16" and config["qk_rms_norm_cross"] is True and "pe_mode" not in config
    latent = dict(resolution=64, in_channels=8, out_channels=8, model_channels=1280, cond_channels=768, num_blocks=28, num_heads=16,
                  mlp_ratio=4, patch_size=2, num_io_res_blocks=3, io_block_channels=[256], pe_mode="ape", qk_rms_norm=True, use_fp16=True)
    config = _model_config(sc.TrellisLatentFlowTransformer, "TrellisLatentFlowTransformer", latent, None)
    assert config["qk_rms_norm_cross"] is False and config["num_io_res_blocks"] == 3  # the original's default where the file is silent
    assert sc.TrellisLatentFlowTransformer.from_config({**config, "model_channels": 64, "num_blocks": 1, "num_heads": 4}).config.io_block_channels == [256]
    mesh = dict(resolution=64, model_channels=768, latent_channels=8, num_blocks=12, num_heads=12, mlp_ratio=4, attn_mode="swin",
                window_size=8, use_fp16=True, representation_config={"use_color": True})
    config = _model_config(sc.TrellisMeshDecoder, "TrellisMeshDecoder", mesh, {"mean": [0.0] * 8, "std": [1.0] * 8})
    assert config["use_color"] is True and config["latent_std"] == [1.0] * 8 and config["window_size"] == 8
    headless = _model_config(sc.TrellisMeshDecoder, "TrellisMeshDecoder", {**mesh, "num_heads": None}, {"mean": [0.0] * 8, "std": [1.0] * 8})
    assert headless["num_heads"] == 12  # 64 channels per head
    with pytest.raises(ValueError, match="absolute position"):
        _model_config(sc.TrellisLatentFlowTransformer, "TrellisLatentFlowTransformer", {**latent, "pe_mode": "rope"}, None)
    with pytest.raises(ValueError, match="shifted-window"):
        _model_config(sc.TrellisMeshDecoder, "TrellisMeshDecoder", {**mesh, "attn_mode": "full"}, None)
