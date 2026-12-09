"""TriFlow with tiny configurations and random weights: the sparse VAE, the flow transformer and the converter."""

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_model

import sculptors as sc
from convert_triflow_to_sculptors import _check
from sculptors.models.autoencoders.autoencoder_direct3d_s2 import _TorchsparseConv3d
from sculptors.sparse import ops


def random_voxels(resolution, batch=1, density=0.3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(batch, resolution, resolution, resolution, generator=g) < density).nonzero().int()


def test_torchsparse_kernel_layout():
    """The kernel is read as torchsparse lays it out: offset (dx, dy, dz) at index (dx+1) + 3 (dy+1) + 9 (dz+1),
    and the output at p sums the input at p + offset."""
    torch.manual_seed(0)
    coords = random_voxels(6)
    x = sc.SparseTensor(coords, torch.randn(len(coords), 3), 6)
    conv = _TorchsparseConv3d(3, 5)
    expected = torch.zeros(len(coords), 5) + conv.conv.bias
    for z in range(3):
        for y in range(3):
            for xx in range(3):
                q = coords.clone()
                q[:, 1:] += torch.tensor([xx - 1, y - 1, z - 1], dtype=torch.int32)
                rows = x.lookup(q)
                hit = rows >= 0
                expected[hit] += x.feats[rows[hit].long()] @ conv.conv.kernel[xx + 3 * y + 9 * z]
    with torch.no_grad():
        assert torch.allclose(conv(x).feats, expected, atol=1e-5)
    one = _TorchsparseConv3d(3, 5, 1)
    assert one.conv.kernel.shape == (3, 5)


def test_cross_attention_to_a_sparse_condition_stays_in_its_sample():
    torch.manual_seed(0)
    q, k, v = torch.randn(7, 8), torch.randn(5, 8), torch.randn(5, 8)
    batch, kv_batch = torch.tensor([0, 1, 0, 1, 1, 0, 1]), torch.tensor([1, 0, 1, 1, 0])
    out = ops.sparse_cross_attention(q, batch, k, v, 2, kv_batch=kv_batch)
    heads = lambda t: t.reshape(t.shape[0], 2, 4).transpose(0, 1)
    for b in (0, 1):
        expected = F.scaled_dot_product_attention(heads(q[batch == b]), heads(k[kv_batch == b]), heads(v[kv_batch == b]))
        assert torch.allclose(out[batch == b], expected.transpose(0, 1).reshape(-1, 8), atol=1e-6)
    with pytest.raises(ValueError):
        ops.sparse_cross_attention(q, batch, k[:2], v[:2], 2, kv_batch=torch.tensor([1, 1]))


def tiny_vae(**kwargs):
    config = dict(in_channels=3, out_channels=4, latent_channels=4, resolution=4, encoder_channels=512, encoder_blocks=1,
                  encoder_heads=8, decoder_channels=64, decoder_blocks=2, decoder_heads=2, window_size=2)
    return sc.Direct3DS2SparseVAE(**{**config, **kwargs}).eval()


def test_vae_pools_eight_times_and_decodes_onto_the_given_voxels():
    torch.manual_seed(0)
    vae = tiny_vae(decoder_channel_down_factors=(2, 4, 4))
    assert vae.upsampling_factor == 8
    coords = random_voxels(32, batch=2, density=0.02)
    x = sc.SparseTensor(coords, torch.randn(len(coords), 3), 32)
    with torch.no_grad():
        z = vae.encode(x).latents
        expected = torch.unique(torch.cat([coords[:, :1], coords[:, 1:] // 8], 1), dim=0)
        assert z.resolution == 4 and z.feats.shape[1] == 4 and torch.equal(z.coords, expected.int())
        order = torch.randperm(len(coords))
        out = vae.decode(z, coords[order]).sample
        assert torch.equal(out.coords, coords[order]) and out.feats.shape == (len(coords), 4) and out.feats.abs().max() <= 1
        assert torch.allclose(vae(x).sample.feats, out.feats[torch.argsort(order)], atol=1e-5)
        full = vae.decode(z).sample
        assert len(full) == 512 * len(z) and full.resolution == 32
        # a sample's result does not depend on the other samples of the batch
        alone = vae.decode(sc.SparseTensor(z.coords[z.coords[:, 0] == 0], z.feats[z.coords[:, 0] == 0], 4),
                           coords[coords[:, 0] == 0]).sample
        assert torch.allclose(alone.feats, vae.decode(z, coords).sample.feats[coords[:, 0] == 0], atol=1e-5)
        with pytest.raises(ValueError):
            vae.decode(sc.SparseTensor(z.coords[:1], z.feats[:1], 4), coords)


def test_flow_transformer_conditions_each_sample_on_its_own_shape():
    torch.manual_seed(0)
    model = sc.TriFlowTransformer(resolution=8, in_channels=4, out_channels=4, model_channels=48, cond_channels=48, num_blocks=2,
                                  num_heads=4, io_block_channels=(24,), shape_latent_channels=4).eval()
    coords, shape_coords = random_voxels(8, batch=2, density=0.2), random_voxels(8, batch=2, density=0.1, seed=1)
    x, shape = sc.SparseTensor(coords, torch.randn(len(coords), 4), 8), sc.SparseTensor(shape_coords, torch.randn(len(shape_coords), 4), 8)
    t, faces, quads = torch.tensor([500.0, 100.0]), torch.tensor([4000.0, 800.0]), torch.tensor([0.95, 0.5])
    with torch.no_grad():
        out = model(x, t, shape, faces, quads).sample
        assert torch.equal(out.coords, x.coords) and out.feats.shape == x.feats.shape
        for b in (0, 1):
            pick = lambda s: sc.SparseTensor(s.coords[s.coords[:, 0] == b] * torch.tensor([0, 1, 1, 1], dtype=torch.int32),
                                             s.feats[s.coords[:, 0] == b], 8)
            alone = model(pick(x), t[b:b + 1], pick(shape), faces[b:b + 1], quads[b:b + 1]).sample
            assert torch.allclose(alone.feats, out.feats[coords[:, 0] == b], atol=1e-4)
        assert not torch.allclose(model(x, t, shape, faces * 2, quads).sample.feats, out.feats)
    assert torch.isclose(model.face_count_embedder.scale_factor, 1000 / torch.log(torch.tensor(1e6 + 1)))
    assert "face_count_embedder.scale_factor" in model.state_dict()


def test_converter_checks_names_and_shapes(tmp_path):
    vae = tiny_vae()
    path = str(tmp_path / "vae.safetensors")
    save_model(vae, path)
    _check(path, sc.Direct3DS2SparseVAE, dict(vae.config))
    with pytest.raises(ValueError, match="wrong shapes"):
        _check(path, sc.Direct3DS2SparseVAE, {**vae.config, "out_channels": 5})


# -- geometry ----------------------------------------------------------------------------------------------------
import numpy as np

from sculptors.pipelines.triflow.constrained_qem import _has_fork, simplify_constrained
from sculptors.pipelines.triflow.geometry import (SurfaceIndex, _barycentric, geodesic_bilateral_filter, pack_mesh,
                                                  priority_watershed, split_long_edges)


def ellipsoid(subdivisions=2):
    trimesh = pytest.importorskip("trimesh")
    m = trimesh.creation.icosphere(subdivisions)
    return m.vertices * np.array([1.0, 0.7, 0.5]), m.faces


def test_ground_truth_field_rebuilds_its_mesh():
    """Fed the exact nearest-vertex field of a coarse mesh, the reconstruction returns that mesh."""
    v, f = ellipsoid(2)
    proc = sc.TriFlowMeshProcessor(resolution=128, latent_resolution=16)
    inputs = proc.preprocess(sc.Mesh(torch.tensor(v, dtype=torch.float32), torch.tensor(f)))
    shape = inputs.shapes[0]
    assert shape.voxel_coords.max() < 128 and shape.sdf_values.abs().max() <= 1 and shape.sdf_values.min() < 0
    grid_v = (v - shape.center.numpy()) * shape.scale + 64
    index = SurfaceIndex(grid_v, f)
    centres = shape.voxel_coords.numpy() + 0.5
    closest, face, _ = index.closest(centres)
    nearest = f[face, _barycentric(torch.as_tensor(closest), index.tri[torch.as_tensor(face)]).argmax(1).numpy()]
    field = sc.SparseTensor(inputs.voxel_coords, torch.as_tensor((grid_v[nearest] - centres) / 128, dtype=torch.float32), 128)
    out = proc.postprocess(field, [shape], face_count=len(f))[0]
    assert out.num_faces == len(f) and out.num_vertices == len(v)
    from scipy.spatial import cKDTree
    assert cKDTree(v).query(out.vertices.numpy())[0].max() < 1e-5  # back at the input's scale and position


def test_signed_distance_and_closest_points():
    v, f = ellipsoid(3)
    index = SurfaceIndex(v * 20, f, spacing=0.25)
    points = np.array([[0.0, 0.0, 0.0], [25.0, 0.0, 0.0], [19.5, 0.0, 0.0], [0.0, 0.0, 30.0]])
    sdf = index.signed_distance(points, max_distance=6.0)
    assert sdf[0] != sdf[0] and sdf[3] != sdf[3]  # nan beyond the band
    assert 4.5 < sdf[1] < 5.5 and -1 < sdf[2] < 0


def test_split_long_edges_keeps_the_surface():
    v, f = ellipsoid(1)
    v = v * 10
    sv, sf = split_long_edges(v, f, 2.0)
    e = np.concatenate([sf[:, [0, 1]], sf[:, [1, 2]], sf[:, [2, 0]]])
    assert np.linalg.norm(sv[e[:, 0]] - sv[e[:, 1]], axis=1).max() < 2.0
    _, _, dist = SurfaceIndex(v, f, spacing=0.2).closest(sv)
    assert dist.max() < 1e-9
    area = lambda vv, ff: np.linalg.norm(np.cross(vv[ff[:, 1]] - vv[ff[:, 0]], vv[ff[:, 2]] - vv[ff[:, 0]]), axis=1).sum()
    assert np.isclose(area(sv, sf), area(v, f))


def test_bilateral_filter_matches_a_breadth_first_search():
    rng = np.random.default_rng(0)
    coords = np.argwhere(rng.random((6, 6, 6)) < 0.5)
    values = rng.normal(size=(len(coords), 3))
    out = geodesic_bilateral_filter(coords, values, hops=2, sigma_s=1.0, sigma_r=0.7, chunk=7)
    where = {tuple(c): i for i, c in enumerate(coords.tolist())}
    for i, c in enumerate(coords.tolist()):
        dist, queue = {tuple(c): 0}, [tuple(c)]
        while queue:
            p = queue.pop(0)
            if dist[p] == 2:
                continue
            for s in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                q = (p[0] + s[0], p[1] + s[1], p[2] + s[2])
                if q in where and q not in dist:
                    dist[q] = dist[p] + 1
                    queue.append(q)
        j = np.array([where[p] for p in dist])
        w = np.exp(-(np.array(list(dist.values())) / 2 + ((values[j] - values[i]) ** 2).sum(1) / (2 * 0.49)))
        assert np.allclose(out[i], (w[:, None] * values[j]).sum(0) / w.sum())


def test_pack_mesh_and_watershed():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1e-7, 0, 0], [5, 5, 5]], dtype=float)
    f = np.array([[0, 1, 2], [3, 1, 2], [0, 2, 1], [0, 0, 1]])
    pv, pf = pack_mesh(v, f)
    assert len(pv) == 3 and len(pf) == 1  # welded, the repeat and the degenerate dropped, the unused vertex gone
    # a strip of 6 x 2 vertices, one voxel at each: the left half points to vertex 0, the right half to vertex 10
    xs = np.arange(6, dtype=float)
    v = np.stack([np.repeat(xs, 2), np.tile([0.0, 1.0], 6), np.zeros(12)], 1) + 0.5  # at the voxel centres
    f = np.concatenate([[[2 * i, 2 * i + 2, 2 * i + 1], [2 * i + 1, 2 * i + 2, 2 * i + 3]] for i in range(5)])
    coords = np.floor(v).astype(int)
    goal = np.where(v[:, :1] <= 3, v[0], v[10])
    targets, seeds = priority_watershed(v, f, coords, goal - (coords + 0.5), root_threshold=0.5)
    assert np.array_equal(seeds, np.where(v[:, 0] <= 3, 0, 10)) and np.allclose(targets, goal)


@pytest.mark.skipif(not _has_fork(), reason="TriFlow's compiled fork of pyfqmr is not installed")
def test_constrained_collapse_matches_the_fork():
    v, f = ellipsoid(4)
    v = v * 50
    a = simplify_constrained(v, f, 800, 12.0, backend="fork")
    b = simplify_constrained(v, f, 800, 12.0, backend="python")
    assert np.array_equal(a[1], b[1]) and np.allclose(a[0], b[0], atol=1e-6)


# -- the pipeline --------------------------------------------------------------------------------------------------
def tiny_triflow_pipeline():
    torch.manual_seed(0)
    sdf_vae = tiny_vae(in_channels=1, out_channels=1)
    nvf_vae = tiny_vae(in_channels=14, out_channels=4, decoder_channel_down_factors=(2, 4, 4))
    transformer = sc.TriFlowTransformer(resolution=4, model_channels=48, cond_channels=48, num_blocks=1, num_heads=4,
                                        io_block_channels=(24,), in_channels=4, out_channels=4, shape_latent_channels=4).eval()
    pipe = sc.TriFlowPipeline(sdf_vae=sdf_vae, nvf_vae=nvf_vae, transformer=transformer,
                              scheduler=sc.FlowMatchEulerScheduler(timestep_scale=1000.0))
    assert (pipe.mesh_processor.config.resolution, pipe.mesh_processor.config.latent_resolution) == (32, 4)  # from the models
    return pipe


def test_pipeline_call(sphere, tmp_path):
    import inspect

    assert "@torch.no_grad()" in inspect.getsource(sc.TriFlowPipeline.__call__)
    pipe = tiny_triflow_pipeline()
    moved = sphere.transformed(3.0, [1.0, -2.0, 0.5])
    run = lambda **kw: pipe(kw.pop("mesh", moved), num_inference_steps=2, **kw)
    out = run(generator=torch.Generator().manual_seed(0), face_count=300)
    assert isinstance(out, sc.MeshOutput) and len(out.meshes) == len(out.reports) == 1
    mesh = out.meshes[0]
    assert mesh.num_faces > 0 and out.reports[0]["target_face_count"] == 300 and mesh.metadata["pipeline"]
    lo, hi = mesh.bounds
    assert (lo >= moved.bounds[0] - 0.2).all() and (hi <= moved.bounds[1] + 0.2).all()  # at the input's place
    again = run(generator=torch.Generator().manual_seed(0), face_count=300).meshes[0]
    assert torch.equal(mesh.faces, again.faces) and torch.equal(mesh.vertices, again.vertices)
    latent = run(generator=torch.Generator().manual_seed(0), output_type="latent").latents[0]
    noise = torch.randn(latent.feats.shape, generator=torch.Generator().manual_seed(5))
    a = run(latents=noise, generator=torch.Generator().manual_seed(1), output_type="latent").latents[0]
    b = run(latents={"field": noise}, generator=torch.Generator().manual_seed(2), output_type="latent").latents[0]
    assert torch.equal(a.feats, b.feats)  # the same noise, by value or by stage name, whatever the generator
    field = run(generator=torch.Generator().manual_seed(0), output_type="field").fields[0]
    assert field.feats.shape[1] == 3 and field.resolution == 32
    steps = []
    run(output_type="latent", callback_on_step_end=lambda p, stage, i, t, data: steps.append((stage, i)))
    assert steps == [("field", 0), ("field", 1)]
    with pytest.raises(ValueError, match="output_type"):
        run(output_type="nope")
    pipe.save_pretrained(str(tmp_path / "pipe"))
    loaded = sc.Pipeline.from_pretrained(str(tmp_path / "pipe"))
    assert isinstance(loaded, sc.TriFlowPipeline) and isinstance(loaded.mesh_processor, sc.TriFlowMeshProcessor)

