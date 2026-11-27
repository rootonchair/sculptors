"""export_to_glb / export_to_obj / export_to_ply."""

from __future__ import annotations

import io
import json
import os
import struct
from typing import Optional, Union

import numpy as np
import PIL.Image
import torch

from ..core.mesh import Asset, Material, Mesh


def _split(obj: Union[Mesh, Asset]) -> tuple[Mesh, Optional[Material]]:
    if isinstance(obj, Asset):
        return obj.mesh, obj.material
    if isinstance(obj, Mesh):
        return obj, None
    raise TypeError(f"expected a Mesh or an Asset, got {type(obj).__name__}")


def _to_uint8(t: torch.Tensor) -> np.ndarray:
    return (t.detach().float().cpu().clamp(0, 1) * 255).round().to(torch.uint8).numpy()


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    PIL.Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def material_images(material: Material) -> dict[str, np.ndarray]:
    """uint8 images as glTF wants them: base colour RGB(A), and occlusion/roughness/metallic packed in R/G/B."""
    out = {}
    if material.base_color is not None:
        rgb = _to_uint8(material.base_color)
        out["base_color"] = np.concatenate([rgb, _to_uint8(material.alpha)], -1) if material.alpha is not None else rgb
    if material.metallic is not None or material.roughness is not None:
        ref = material.roughness if material.roughness is not None else material.metallic
        h, w = ref.shape[:2]
        orm = np.full((h, w, 3), 255, np.uint8)
        if material.roughness is not None:
            orm[..., 1] = _to_uint8(material.roughness)[..., 0]
        if material.metallic is not None:
            orm[..., 2] = _to_uint8(material.metallic)[..., 0]
        out["metallic_roughness"] = orm
    return out


def export_to_glb(obj: Union[Mesh, Asset], path: Optional[str] = None) -> Union[str, bytes]:
    """Write a binary glTF 2.0 file. Returns ``path``, or the bytes when ``path`` is None."""
    mesh, material = _split(obj)
    mesh = mesh.to("cpu")
    views, accessors, blob = [], [], bytearray()

    def add_view(data: bytes, target: Optional[int] = None) -> int:
        while len(blob) % 4:
            blob.append(0)
        view = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            view["target"] = target
        blob.extend(data)
        views.append(view)
        return len(views) - 1

    def add_accessor(arr: np.ndarray, ctype: int, kind: str, target: int, bounds: bool = False) -> int:
        acc = {"bufferView": add_view(arr.tobytes(), target), "componentType": ctype, "count": int(arr.shape[0]), "type": kind}
        if bounds and arr.shape[0]:
            acc["min"], acc["max"] = arr.min(0).tolist(), arr.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    attributes = {"POSITION": add_accessor(mesh.vertices.numpy().astype("<f4"), 5126, "VEC3", 34962, bounds=True)}
    normals = mesh.normals if mesh.normals is not None else (mesh.vertex_normals() if mesh.num_faces else None)
    if normals is not None:
        attributes["NORMAL"] = add_accessor(normals.numpy().astype("<f4"), 5126, "VEC3", 34962)
    if mesh.uvs is not None:
        attributes["TEXCOORD_0"] = add_accessor(mesh.uvs.numpy().astype("<f4"), 5126, "VEC2", 34962)
    if "color" in mesh.vertex_attrs:
        attributes["COLOR_0"] = add_accessor(mesh.vertex_attrs["color"][:, :3].numpy().astype("<f4"), 5126, "VEC3", 34962)
    primitive = {"attributes": attributes, "mode": 4}
    if mesh.num_faces:
        primitive["indices"] = add_accessor(mesh.faces.numpy().astype("<u4").reshape(-1, 1), 5125, "SCALAR", 34963)

    gltf = {
        "asset": {"version": "2.0", "generator": "sculptors"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [primitive]}],
    }
    if material is not None and mesh.uvs is not None:
        images = material_images(material)
        pbr, gltf["images"], gltf["textures"] = {}, [], []
        for name, key in (("base_color", "baseColorTexture"), ("metallic_roughness", "metallicRoughnessTexture")):
            if name in images:
                gltf["images"].append({"bufferView": add_view(_png(images[name])), "mimeType": "image/png"})
                gltf["textures"].append({"source": len(gltf["images"]) - 1, "sampler": 0})
                pbr[key] = {"index": len(gltf["textures"]) - 1}
        if "metallic_roughness" not in images:
            pbr.update(metallicFactor=0.0, roughnessFactor=1.0)
        if gltf["images"]:
            gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
            mat = {"pbrMetallicRoughness": pbr, "doubleSided": True}
            if material.alpha is not None:
                mat["alphaMode"] = "BLEND"
            gltf["materials"] = [mat]
            primitive["material"] = 0
        else:
            del gltf["images"], gltf["textures"]
    if isinstance(obj, Asset) and obj.provenance:
        gltf["asset"]["extras"] = {"provenance": json.loads(json.dumps(obj.provenance, default=str))}

    while len(blob) % 4:
        blob.append(0)
    gltf["bufferViews"], gltf["accessors"], gltf["buffers"] = views, accessors, [{"byteLength": len(blob)}]
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    data = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(blob))
    data += struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\x00") + bytes(blob)
    if path is None:
        return data
    with open(path, "wb") as f:
        f.write(data)
    return path


def export_to_obj(obj: Union[Mesh, Asset], path: str) -> str:
    """Write a Wavefront OBJ. With a material and UVs, also writes ``<name>.mtl`` and PNG maps next to it."""
    mesh, material = _split(obj)
    mesh = mesh.to("cpu")
    stem = os.path.splitext(path)[0]
    lines = []
    has_uv = mesh.uvs is not None
    if material is not None and has_uv:
        images = material_images(material)
        mtl = ["newmtl material0", "Kd 1 1 1"]
        for name, key in (("base_color", "map_Kd"), ("metallic_roughness", "map_Pr")):
            if name in images:
                PIL.Image.fromarray(images[name]).save(f"{stem}_{name}.png")
                mtl.append(f"{key} {os.path.basename(stem)}_{name}.png")
        with open(stem + ".mtl", "w") as f:
            f.write("\n".join(mtl) + "\n")
        lines += [f"mtllib {os.path.basename(stem)}.mtl", "usemtl material0"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in mesh.vertices.tolist()]
    if has_uv:
        lines += [f"vt {u:.6f} {1 - v:.6f}" for u, v in mesh.uvs.tolist()]  # OBJ has v pointing up
    fmt = "f {0}/{0} {1}/{1} {2}/{2}" if has_uv else "f {0} {1} {2}"
    lines += [fmt.format(a + 1, b + 1, c + 1) for a, b, c in mesh.faces.tolist()]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


def export_to_ply(obj: Union[Mesh, Asset], path: str) -> str:
    """Write a binary little-endian PLY (positions, faces, and vertex colours when present)."""
    mesh, _ = _split(obj)
    mesh = mesh.to("cpu")
    color = mesh.vertex_attrs.get("color")
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {mesh.num_vertices}",
              "property float x", "property float y", "property float z"]
    dtype = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if color is not None:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
        dtype += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    header += [f"element face {mesh.num_faces}", "property list uchar int vertex_indices", "end_header"]
    verts = np.zeros(mesh.num_vertices, dtype)
    for i, a in enumerate("xyz"):
        verts[a] = mesh.vertices[:, i].numpy()
    if color is not None:
        rgb = _to_uint8(color[:, :3])
        for i, a in enumerate(("red", "green", "blue")):
            verts[a] = rgb[:, i]
    faces = np.zeros(mesh.num_faces, [("n", "u1"), ("i", "<i4", 3)])
    faces["n"], faces["i"] = 3, mesh.faces.numpy()
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(verts.tobytes())
        f.write(faces.tobytes())
    return path
