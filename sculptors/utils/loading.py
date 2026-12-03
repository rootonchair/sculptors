"""load_image and load_mesh: plain loaders, as in ``diffusers.utils``."""

from __future__ import annotations

import io
import json
import os
import struct
from typing import Union

import numpy as np
import PIL.Image
import PIL.ImageOps

from .mesh import Mesh


def _read_bytes(source: str) -> bytes:
    if source.startswith(("http://", "https://")):
        import urllib.request

        with urllib.request.urlopen(source, timeout=30) as r:
            return r.read()
    with open(source, "rb") as f:
        return f.read()


def load_image(image: Union[str, PIL.Image.Image]) -> PIL.Image.Image:
    """
    Load an image and convert it to RGB.

    The conversion drops an alpha channel. For the image-to-3D pipelines the alpha channel of a cut-out is the
    object mask, so open such files with `PIL.Image.open` and pass the RGBA image, or use [`pipeline`], which
    keeps it.

    Args:
        image (`str` or `PIL.Image.Image`):
            A path, a URL or an image.

    Returns:
        `PIL.Image.Image`: The image in RGB, with its EXIF orientation applied.
    """
    if isinstance(image, str):
        image = PIL.Image.open(io.BytesIO(_read_bytes(image)))
    elif not isinstance(image, PIL.Image.Image):
        raise ValueError("load_image takes a path, a URL or a PIL image")
    return PIL.ImageOps.exif_transpose(image).convert("RGB")


# -- mesh formats ----------------------------------------------------------------
def _load_obj(data: bytes) -> Mesh:
    verts, faces = [], []
    for line in data.decode("utf-8", "replace").splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            faces.extend([idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1))  # fan-triangulate polygons
    return Mesh(np.asarray(verts, np.float32).reshape(-1, 3), np.asarray(faces, np.int64).reshape(-1, 3))


def _weld(tri: np.ndarray) -> Mesh:
    """(F, 3, 3) triangle soup -> indexed mesh with exact-duplicate vertices merged."""
    verts, inv = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    return Mesh(verts, inv.reshape(-1, 3))


def _load_stl(data: bytes) -> Mesh:
    if len(data) >= 84:
        (n,) = struct.unpack_from("<I", data, 80)
        if len(data) == 84 + 50 * n:  # binary
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
            return _weld(rec["v"].astype(np.float32))
    pts = [[float(x) for x in line.split()[1:4]] for line in data.decode("ascii", "replace").splitlines() if line.strip().startswith("vertex")]
    return _weld(np.asarray(pts, np.float32).reshape(-1, 3, 3))


_PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4", "float": "f4", "double": "f8",
              "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2", "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}


def _load_ply(data: bytes) -> Mesh:
    end = data.index(b"end_header") + len(b"end_header")
    end = data.index(b"\n", end) + 1
    header = data[:end].decode("ascii").splitlines()
    fmt = next(l.split()[1] for l in header if l.startswith("format"))
    elements, cur = [], None
    for l in header:
        tok = l.split()
        if tok[:1] == ["element"]:
            cur = {"name": tok[1], "count": int(tok[2]), "props": []}
            elements.append(cur)
        elif tok[:1] == ["property"] and cur is not None:
            cur["props"].append(tok[1:])
    verts = faces = None
    if fmt == "ascii":
        lines = data[end:].decode("ascii").split("\n")
        pos = 0
        for el in elements:
            rows = [l.split() for l in lines[pos : pos + el["count"]]]
            pos += el["count"]
            if el["name"] == "vertex":
                names = [p[-1] for p in el["props"]]
                cols = [names.index(a) for a in "xyz"]
                verts = np.asarray([[float(r[c]) for c in cols] for r in rows], np.float32)
            elif el["name"] == "face":
                faces = [[int(x) for x in r[1 : 1 + int(r[0])]] for r in rows]
    else:
        e = "<" if fmt == "binary_little_endian" else ">"
        off = end
        for el in elements:
            if all(p[0] != "list" for p in el["props"]):
                dt = np.dtype([(p[1], e + _PLY_TYPES[p[0]]) for p in el["props"]])
                arr = np.frombuffer(data, dt, el["count"], off)
                off += dt.itemsize * el["count"]
                if el["name"] == "vertex":
                    verts = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float32)
            elif el["name"] == "face" and len(el["props"]) == 1:
                ct, it = (np.dtype(e + _PLY_TYPES[t]) for t in el["props"][0][1:3])
                faces = []
                for _ in range(el["count"]):
                    k = int(np.frombuffer(data, ct, 1, off)[0])
                    off += ct.itemsize
                    faces.append(np.frombuffer(data, it, k, off).tolist())
                    off += it.itemsize * k
            else:
                raise ValueError(f"unsupported PLY element {el['name']!r} with list properties")
    if verts is None:
        raise ValueError("PLY file has no vertex element")
    tris = [[f[0], f[i], f[i + 1]] for f in (faces or []) for i in range(1, len(f) - 1)]
    return Mesh(verts, np.asarray(tris, np.int64).reshape(-1, 3))


_GLTF_DTYPE = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_GLTF_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _load_glb(data: bytes) -> Mesh:
    """Geometry of every mesh primitive in the default scene, with node transforms applied. Materials are ignored."""
    magic, _, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError("not a GLB file")
    off, gltf, binary = 12, None, b""
    while off < length:
        clen, ctype = struct.unpack_from("<I4s", data, off)
        chunk = data[off + 8 : off + 8 + clen]
        gltf, binary = (json.loads(chunk), binary) if ctype == b"JSON" else (gltf, chunk)
        off += 8 + clen

    def accessor(i):
        acc = gltf["accessors"][i]
        view = gltf["bufferViews"][acc["bufferView"]]
        dt, nc = np.dtype(_GLTF_DTYPE[acc["componentType"]]), _GLTF_NCOMP[acc["type"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = view.get("byteStride") or dt.itemsize * nc
        raw = np.frombuffer(binary, np.uint8, offset=start, count=stride * (acc["count"] - 1) + dt.itemsize * nc)
        if stride == dt.itemsize * nc:
            return raw.view(dt).reshape(acc["count"], nc)
        rows = np.lib.stride_tricks.as_strided(raw, (acc["count"], dt.itemsize * nc), (stride, 1))
        return np.ascontiguousarray(rows).view(dt).reshape(acc["count"], nc)

    def local(node):
        if "matrix" in node:
            return np.asarray(node["matrix"], np.float64).reshape(4, 4).T
        m = np.eye(4)
        x, y, z, w = node.get("rotation", [0, 0, 0, 1])
        m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        m[:3, :3] *= np.asarray(node.get("scale", [1, 1, 1]))[None]
        m[:3, 3] = node.get("translation", [0, 0, 0])
        return m

    verts, faces, uvs, nv = [], [], [], 0

    def visit(i, parent):
        nonlocal nv
        node = gltf["nodes"][i]
        m = parent @ local(node)
        if "mesh" in node:
            for prim in gltf["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4:
                    continue
                p = accessor(prim["attributes"]["POSITION"]).astype(np.float64)
                verts.append((p @ m[:3, :3].T + m[:3, 3]).astype(np.float32))
                idx = accessor(prim["indices"]).reshape(-1) if "indices" in prim else np.arange(p.shape[0])
                faces.append(idx.astype(np.int64).reshape(-1, 3) + nv)
                uvs.append(accessor(prim["attributes"]["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in prim["attributes"] else None)
                nv += p.shape[0]
        for c in node.get("children", []):
            visit(c, m)

    scenes = gltf.get("scenes") or [{"nodes": list(range(len(gltf.get("nodes", []))))}]
    for root in scenes[gltf.get("scene", 0)]["nodes"]:
        visit(root, np.eye(4))
    if not verts:
        raise ValueError("GLB file contains no triangle meshes")
    uv = np.concatenate(uvs) if all(u is not None for u in uvs) else None
    return Mesh(np.concatenate(verts), np.concatenate(faces), uvs=uv)


_LOADERS = {".obj": _load_obj, ".stl": _load_stl, ".ply": _load_ply, ".glb": _load_glb}


def load_mesh(mesh: Union[str, Mesh]) -> Mesh:
    """
    Load a mesh from a file.

    `.obj`, `.ply`, `.stl` and `.glb` are read by the library; other formats are read through trimesh when it
    is installed. Polygons are split into triangle fans. Of a GLB, the geometry and the UVs of every mesh of
    the default scene are read, with the node transforms applied; materials are not read.

    Args:
        mesh (`str` or [`Mesh`]):
            A path or a URL. A [`Mesh`] is returned as it is.

    Returns:
        [`Mesh`]: The mesh on the CPU.
    """
    if isinstance(mesh, Mesh):
        return mesh
    ext = os.path.splitext(mesh.split("?")[0])[1].lower()
    if ext in _LOADERS:
        return _LOADERS[ext](_read_bytes(mesh))
    try:
        import trimesh
    except ImportError as e:
        raise ValueError(f"unsupported mesh format {ext!r}; install trimesh for more formats") from e
    return Mesh.from_trimesh(trimesh.load(mesh, force="mesh"))
