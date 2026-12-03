"""Unit layer: mesh ops on known shapes."""

import math

import pytest
import torch

import sculptors as sc
from sculptors import Mesh, SDFGrid
from sculptors.eval import evaluate_mesh, surface_metrics
from sculptors.geom import (
    closest_point_on_triangle,
    decimate,
    extract_surface,
    fill_holes,
    is_watertight,
    lathe_rebuild,
    merge_vertices,
    mesh_to_sdf,
    normalize_to_unit_cube,
    topology_report,
    uv_unwrap,
    watertight,
)
from sculptors.raster import bake_texture, rasterize
from sculptors.testing import sphere_sdf, torus_mesh


def signed_volume(mesh: Mesh) -> float:
    v = mesh.vertices[mesh.faces]
    return float((v[:, 0] * torch.cross(v[:, 1], v[:, 2], dim=-1)).sum() / 6)


def test_surface_nets_sphere(sphere):
    assert topology_report(sphere)["watertight"] and topology_report(sphere)["connected_components"] == 1
    assert (sphere.vertices.norm(dim=-1) - 0.35).abs().max() < 2e-3
    assert signed_volume(sphere) == pytest.approx(4 / 3 * math.pi * 0.35**3, rel=0.02)  # positive: outward winding


def test_surface_nets_sparse_equals_dense():
    dense = sphere_sdf(32)
    band = (dense.values.abs() < 0.08).nonzero()
    sparse = SDFGrid(dense.values[band[:, 0], band[:, 1], band[:, 2]], 32, dense.bounds, band)
    a, b = extract_surface(dense), extract_surface(sparse)
    assert a.num_faces == b.num_faces
    assert torch.allclose(a.vertices, b.vertices, atol=1e-6) and torch.equal(a.faces, b.faces)
    assert torch.equal(sparse.to_dense().values.isnan(), ~(dense.values.abs() < 0.08))


def test_surface_nets_torus_genus():
    t = torus_mesh(48)
    rep = topology_report(t)
    assert rep["watertight"]
    assert t.num_vertices - rep["edges"] + t.num_faces == 0  # Euler characteristic of a torus


def test_marching_cubes_optional():
    pytest.importorskip("skimage")
    m = extract_surface(sphere_sdf(32), method="marching_cubes")
    assert signed_volume(m) == pytest.approx(4 / 3 * math.pi * 0.35**3, rel=0.03)


def test_closest_point_on_triangle():
    a, b, c = torch.tensor([0.0, 0, 0]), torch.tensor([1.0, 0, 0]), torch.tensor([0.0, 1, 0])
    p = torch.tensor([[0.2, 0.2, 1.0], [-1.0, -1.0, 0.0], [2.0, -1.0, 0.0], [0.5, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 3.0, 0.0]])
    expected = torch.tensor([[0.2, 0.2, 0], [0, 0, 0], [1, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0], [0, 1, 0]])
    assert torch.allclose(closest_point_on_triangle(p, a, b, c), expected, atol=1e-6)


def test_mesh_to_sdf_distance_and_sign(sphere):
    grid = mesh_to_sdf(sphere, 64)
    h = float(grid.voxel_size[0])
    pts = grid.bounds[0] + grid.coords.float() * grid.voxel_size
    analytic = pts.norm(dim=-1) - 0.35
    # outside the shell the value is distance - shell; deep inside it is -distance
    outside = analytic > 0.87 * h
    assert (grid.values[outside] + 0.87 * h - analytic[outside]).abs().max() < 0.1 * h
    inside = analytic < -1.1 * h
    assert (grid.values[inside] - analytic[inside]).abs().max() < 0.1 * h


def test_watertight_closes_open_mesh(sphere):
    half = Mesh(sphere.vertices, sphere.faces[sphere.vertices[sphere.faces][:, :, 0].mean(1) > 0]).compact()
    assert not is_watertight(half)
    closed = watertight(half, 64)
    assert is_watertight(closed)
    filled = fill_holes(half)
    assert is_watertight(filled) and filled.num_vertices == half.num_vertices + 1


@pytest.mark.parametrize("backend", ["numpy", "meshoptimizer"])
def test_decimate(sphere, backend):
    if backend == "meshoptimizer":
        pytest.importorskip("meshoptimizer")
    out = decimate(sphere, 800, backend=backend)
    assert out.num_faces <= 800 * 1.02 and is_watertight(out)
    assert surface_metrics(out, sphere, 20_000, f_threshold=0.02)["f_score"] > 0.99
    assert decimate(sphere, 10**9) is sphere


def test_decimate_hard_budget(sphere):
    pytest.importorskip("meshoptimizer")
    assert decimate(sphere, 40, hard_budget=True).num_faces <= 40


@pytest.mark.parametrize("method", ["per_triangle", "box", "xatlas"])
def test_uv_unwrap_and_bake(sphere, method):
    if method == "xatlas":
        pytest.importorskip("xatlas")
    mesh = uv_unwrap(decimate(sphere, 600), method)
    assert mesh.uvs.shape == (mesh.num_vertices, 2) and mesh.uvs.min() >= 0 and mesh.uvs.max() <= 1
    # positions are preserved by the unwrap
    assert surface_metrics(mesh, sphere, 20_000, f_threshold=0.02)["f_score"] > 0.99
    tex, hit = bake_texture(mesh, lambda p: p + 0.5, size=128)  # bake position as colour
    assert tex.shape == (128, 128, 3) and hit.float().mean() > 0.2
    # covered texels hold a point on the (decimated) sphere surface
    radius = (tex[hit] - 0.5).norm(dim=-1)
    assert (radius - 0.35).abs().max() < 0.02


def test_closest_point_on_mesh(sphere):
    from sculptors.geom import closest_point_on_mesh

    radius = float(sphere.vertices.norm(dim=1).mean())
    direction = torch.nn.functional.normalize(torch.randn(2000, 3, generator=torch.Generator().manual_seed(0)), dim=1)
    points = direction * radius * (1 + 0.1 * torch.rand(2000, 1, generator=torch.Generator().manual_seed(1)))
    closest = closest_point_on_mesh(sphere, points)
    assert (closest.norm(dim=1) - radius).abs().max() < 0.01 * radius  # on the surface
    assert (torch.nn.functional.normalize(closest, dim=1) * direction).sum(1).min() > 0.999  # straight below the point


def test_box_unwrap_charts_do_not_overlap(sphere):
    mesh = uv_unwrap(sphere, "box")
    uv = mesh.uvs[mesh.faces]
    area = ((uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1]) - (uv[:, 1, 1] - uv[:, 0, 1]) * (uv[:, 2, 0] - uv[:, 0, 0])).abs().sum() / 2
    fidx, _, _ = rasterize(torch.cat([mesh.uvs * 2 - 1, torch.zeros(mesh.num_vertices, 1)], 1), mesh.faces, 256, 256)
    covered = (fidx >= 0).float().mean()
    assert area > 0.3  # the atlas is used
    assert abs(float(covered) - float(area)) < 0.05  # texels covered = summed triangle area: no chart lies on another


def test_box_unwrap_puts_stacked_sheets_in_separate_layers():
    from sculptors.geom.uv import _depth_layers

    # two plates facing up, the small one above the middle of the large one
    def plate(n, lo, hi, z):
        g = torch.linspace(lo, hi, n)
        x, y = torch.meshgrid(g, g, indexing="ij")
        i, j = torch.meshgrid(torch.arange(n - 1), torch.arange(n - 1), indexing="ij")
        a = (i * n + j).reshape(-1)
        return torch.stack([x, y, torch.full_like(x, z)], -1).reshape(-1, 3), torch.cat([torch.stack([a, a + n, a + 1], 1), torch.stack([a + 1, a + n, a + n + 1], 1)])

    (v0, f0), (v1, f1) = plate(21, 0.0, 1.0, 0.0), plate(9, 0.3, 0.7, 0.02)
    vertices, faces = torch.cat([v0, v1]), torch.cat([f0, f1 + v0.shape[0]])
    layer = _depth_layers(vertices, faces, torch.full((faces.shape[0],), 2), size=256)  # every face looks along +z
    centre = vertices[faces].mean(1)
    under = (centre[:, :2] > 0.32).all(1) & (centre[:, :2] < 0.68).all(1) & (centre[:, 2] == 0)
    assert (layer[f0.shape[0]:] == 0).all()  # the upper plate is in front
    assert (layer[:f0.shape[0]][under[:f0.shape[0]]] == 1).all()  # what it hides is the second sheet
    assert (layer[:f0.shape[0]][(centre[:f0.shape[0], :2] < 0.25).any(1)] == 0).all()  # what it does not hide is not


def test_rasterize_triangle_and_depth():
    pos = torch.tensor([[-1.0, -1, 0.5], [1, -1, 0.5], [-1, 1, 0.5], [-1.0, -1, 0.2], [0, -1, 0.2], [-1, 0, 0.2]])
    faces = torch.tensor([[0, 1, 2], [3, 4, 5]])
    fidx, bary, depth = rasterize(pos, faces, 64, 64, tile=16)
    assert (fidx >= 0).float().mean() == pytest.approx(0.5, abs=0.03)
    assert fidx[2, 2] == 1 and depth[2, 2] == pytest.approx(0.2)  # the nearer triangle wins
    assert fidx[2, 50] == 0 and fidx[60, 60] == -1
    assert torch.allclose(bary[fidx >= 0].sum(-1), torch.ones(1), atol=1e-5)
    flipped = rasterize(pos, faces[:, [0, 2, 1]], 64, 64)[0]
    assert torch.equal(flipped, fidx)  # two-sided


def test_lathe_rebuild(sphere):
    out = lathe_rebuild(sphere, axis=1)
    assert is_watertight(out)
    assert surface_metrics(out, sphere, 20_000, f_threshold=0.03)["f_score"] > 0.97


def test_normalize_roundtrip(sphere):
    moved = sphere.transformed(3.0, [1.0, 2.0, 3.0])
    norm, tf = normalize_to_unit_cube(moved)
    assert float(norm.bounds.abs().max()) == pytest.approx(0.5, abs=1e-5)
    assert torch.allclose(tf.undo(norm).vertices, moved.vertices, atol=1e-5)


def test_merge_vertices():
    v = torch.tensor([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    soup = Mesh(v, torch.tensor([[0, 1, 2], [3, 5, 4]]))
    merged = merge_vertices(soup)
    assert merged.num_vertices == 4 and topology_report(merged)["boundary_edges"] == 4


def test_evaluate_mesh(sphere):
    report = evaluate_mesh(sphere, sphere, target_face_count=sphere.num_faces // 2, num_points=20_000, f_threshold=0.03)
    assert report["f_score"] > 0.99 and report["normal_consistency"] > 0.99
    assert report["face_count_error"] == pytest.approx(1.0)
    assert report["non_manifold_edge_ratio"] == 0


def test_build_lods(sphere):
    lods = sc.stages.build_lods(sphere, (1.0, 0.5, 0.25))
    assert lods[0] is sphere
    assert [m.num_faces for m in lods] == sorted((m.num_faces for m in lods), reverse=True)
    assert lods[2].num_faces <= sphere.num_faces * 0.26


def test_sample_field_stays_sparse_on_a_truncated_field():
    """A field that is flat away from the surface, with rounding noise on the plateau, must not pull the whole
    lattice in: the automatic band is capped below the plateau."""
    from sculptors.geom import sample_field

    torch.manual_seed(0)

    def field(p):
        return (((p.norm(dim=1) - 0.6) / 0.02).clamp(-1, 1) + 1e-3 * torch.randn(p.shape[0])).half().float()

    grid = sample_field(field, 1.005, 128)
    exact = sample_field(lambda p: p.norm(dim=1) - 0.6, 1.005, 128)
    assert grid.values.shape[0] < 1.5 * exact.values.shape[0] < 0.2 * 129 ** 3
    mesh = sc.geom.extract_surface(grid)
    assert sc.geom.is_watertight(mesh) and abs(float(mesh.vertices.norm(dim=1).mean()) - 0.6) < 0.01
