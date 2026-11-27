import io
import json
import struct

import numpy as np
import PIL.Image
import pytest
import torch

import sculptors as sc
from sculptors.core import Asset, Material, Mesh
from sculptors.geom import uv_unwrap


@pytest.fixture
def asset(sphere):
    mesh = uv_unwrap(sc.geom.decimate(sphere, 300), "per_triangle")
    mat = Material(base_color=torch.rand(16, 16, 3), metallic=torch.rand(16, 16, 1), roughness=torch.rand(16, 16, 1))
    return Asset(mesh, mat, {"repo": "test"})


def test_glb_roundtrip(asset, tmp_path):
    path = sc.export_to_glb(asset, str(tmp_path / "a.glb"))
    back = sc.load_mesh(path)
    assert torch.allclose(back.vertices, asset.mesh.vertices) and torch.equal(back.faces, asset.mesh.faces)
    assert torch.allclose(back.uvs, asset.mesh.uvs)
    data = open(path, "rb").read()
    magic, version, length = struct.unpack_from("<4sII", data)
    assert (magic, version, length) == (b"glTF", 2, len(data))
    jlen = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + jlen])
    assert len(gltf["images"]) == 2 and gltf["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"] == 0
    assert gltf["asset"]["extras"]["provenance"] == {"repo": "test"}
    assert sc.export_to_glb(asset) == data  # bytes when no path is given


def test_glb_is_readable_by_trimesh(asset, tmp_path):
    trimesh = pytest.importorskip("trimesh")
    scene = trimesh.load(sc.export_to_glb(asset, str(tmp_path / "a.glb")))
    geom = next(iter(scene.geometry.values()))
    assert len(geom.faces) == asset.mesh.num_faces


def test_obj_ply_roundtrip(asset, tmp_path):
    obj = sc.load_mesh(sc.export_to_obj(asset, str(tmp_path / "a.obj")))
    assert torch.allclose(obj.vertices, asset.mesh.vertices, atol=1e-5) and torch.equal(obj.faces, asset.mesh.faces)
    assert (tmp_path / "a.mtl").exists() and (tmp_path / "a_base_color.png").exists()
    colored = Mesh(asset.mesh.vertices, asset.mesh.faces, vertex_attrs={"color": torch.rand(asset.mesh.num_vertices, 3)})
    ply = sc.load_mesh(sc.export_to_ply(colored, str(tmp_path / "a.ply")))
    assert torch.allclose(ply.vertices, asset.mesh.vertices) and torch.equal(ply.faces, asset.mesh.faces)


def test_load_ascii_formats(tmp_path):
    (tmp_path / "q.obj").write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1/1 2/2 3/3 4/4\n")
    assert sc.load_mesh(str(tmp_path / "q.obj")).faces.tolist() == [[0, 1, 2], [0, 2, 3]]  # quad fan-triangulated
    (tmp_path / "t.ply").write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
        "element face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n")
    assert sc.load_mesh(str(tmp_path / "t.ply")).num_faces == 1
    (tmp_path / "t.stl").write_text(
        "solid s\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\n"
        "facet normal 0 0 1\nouter loop\nvertex 1 0 0\nvertex 1 1 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid s\n")
    stl = sc.load_mesh(str(tmp_path / "t.stl"))
    assert (stl.num_vertices, stl.num_faces) == (4, 2)  # shared vertices welded


def test_binary_stl(sphere, tmp_path):
    tri = sphere.vertices[sphere.faces].numpy().astype("<f4")
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["v"] = tri
    (tmp_path / "s.stl").write_bytes(b"\0" * 80 + struct.pack("<I", len(tri)) + rec.tobytes())
    back = sc.load_mesh(str(tmp_path / "s.stl"))
    assert (back.num_vertices, back.num_faces) == (sphere.num_vertices, sphere.num_faces)
    assert sc.geom.is_watertight(back)


def test_load_image(tmp_path):
    rgba = PIL.Image.new("RGBA", (8, 6), (255, 0, 0, 128))
    rgba.save(tmp_path / "a.png")
    img = sc.load_image(str(tmp_path / "a.png"))
    assert img.mode == "RGB" and img.size == (8, 6)
    assert sc.load_image(rgba).mode == "RGB"
    with pytest.raises(ValueError):
        sc.load_image(np.zeros((4, 4, 3)))


def test_asset_npz_roundtrip(asset, tmp_path):
    asset.save(str(tmp_path / "a.npz"))
    back = Asset.load(str(tmp_path / "a.npz"))
    assert torch.equal(back.mesh.faces, asset.mesh.faces) and torch.allclose(back.material.base_color, asset.material.base_color)
    assert back.provenance == asset.provenance
