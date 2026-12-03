"""Mesh and Material: the surface types every stage accepts and returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import torch


def _as_tensor(x, dtype) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype)


@dataclass
class Material:
    """PBR maps as (H, W, C) float tensors in [0, 1]. Row 0 is v=0."""

    base_color: Optional[torch.Tensor] = None  # (H, W, 3)
    metallic: Optional[torch.Tensor] = None  # (H, W, 1)
    roughness: Optional[torch.Tensor] = None  # (H, W, 1)
    alpha: Optional[torch.Tensor] = None  # (H, W, 1)

    _fields = ("base_color", "metallic", "roughness", "alpha")

    def to(self, device) -> "Material":
        return Material(**{k: None if getattr(self, k) is None else getattr(self, k).to(device) for k in self._fields})

    def to_dict(self) -> Dict[str, np.ndarray]:
        return {k: getattr(self, k).cpu().numpy() for k in self._fields if getattr(self, k) is not None}

    @classmethod
    def from_dict(cls, d) -> "Material":
        return cls(**{k: torch.as_tensor(np.asarray(d[k])) for k in cls._fields if k in d})


@dataclass
class Mesh:
    """Triangle mesh. ``vertices`` (V, 3) float, ``faces`` (F, 3) long.

    ``material``: PBR textures addressed by ``uvs``; a textured result is a mesh that has one.
    ``metadata``: where the mesh came from (pipeline, repo, settings)."""

    vertices: torch.Tensor
    faces: torch.Tensor
    normals: Optional[torch.Tensor] = None  # (V, 3)
    uvs: Optional[torch.Tensor] = None  # (V, 2), v=0 is texture row 0 (glTF convention)
    vertex_attrs: Dict[str, torch.Tensor] = field(default_factory=dict)
    material: Optional[Material] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.vertices = _as_tensor(self.vertices, torch.float32).reshape(-1, 3)
        self.faces = _as_tensor(self.faces, torch.long).reshape(-1, 3).to(self.vertices.device)
        if self.normals is not None:
            self.normals = _as_tensor(self.normals, torch.float32)
        if self.uvs is not None:
            self.uvs = _as_tensor(self.uvs, torch.float32)
        self.vertex_attrs = {k: _as_tensor(v, torch.float32) for k, v in self.vertex_attrs.items()}

    # -- basic properties -------------------------------------------------
    @property
    def num_vertices(self) -> int:
        return self.vertices.shape[0]

    @property
    def num_faces(self) -> int:
        return self.faces.shape[0]

    @property
    def device(self) -> torch.device:
        return self.vertices.device

    @property
    def bounds(self) -> torch.Tensor:
        """(2, 3) min and max corner."""
        if self.num_vertices == 0:
            return torch.zeros(2, 3)
        return torch.stack([self.vertices.min(0).values, self.vertices.max(0).values])

    def to(self, device) -> "Mesh":
        return Mesh(
            self.vertices.to(device),
            self.faces.to(device),
            None if self.normals is None else self.normals.to(device),
            None if self.uvs is None else self.uvs.to(device),
            {k: v.to(device) for k, v in self.vertex_attrs.items()},
            None if self.material is None else self.material.to(device),
            dict(self.metadata),
        )

    def clone(self) -> "Mesh":
        return Mesh(
            self.vertices.clone(),
            self.faces.clone(),
            None if self.normals is None else self.normals.clone(),
            None if self.uvs is None else self.uvs.clone(),
            {k: v.clone() for k, v in self.vertex_attrs.items()},
            self.material,
            dict(self.metadata),
        )

    # -- geometry helpers -------------------------------------------------
    def face_normals(self, normalize: bool = True) -> torch.Tensor:
        v = self.vertices[self.faces]
        n = torch.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], dim=-1)
        return torch.nn.functional.normalize(n, dim=-1) if normalize else n

    def face_areas(self) -> torch.Tensor:
        return self.face_normals(normalize=False).norm(dim=-1) * 0.5

    def vertex_normals(self) -> torch.Tensor:
        """Area-weighted vertex normals."""
        fn = self.face_normals(normalize=False)
        vn = torch.zeros_like(self.vertices)
        for i in range(3):
            vn.index_add_(0, self.faces[:, i], fn)
        return torch.nn.functional.normalize(vn, dim=-1)

    def transformed(self, scale: float | torch.Tensor = 1.0, offset=0.0) -> "Mesh":
        """Return a copy with ``vertices * scale + offset``."""
        out = self.clone()
        out.vertices = out.vertices * scale + torch.as_tensor(offset, dtype=torch.float32, device=self.device)
        return out

    def select_vertices(self, index: torch.Tensor, faces: torch.Tensor) -> "Mesh":
        """New mesh whose vertex ``i`` is old vertex ``index[i]``; attributes follow, and the material when the
        mesh has UVs (they still address it)."""
        return Mesh(
            self.vertices[index],
            faces,
            None if self.normals is None else self.normals[index],
            None if self.uvs is None else self.uvs[index],
            {k: v[index] for k, v in self.vertex_attrs.items()},
            self.material if self.uvs is not None else None,
            dict(self.metadata),
        )

    def compact(self) -> "Mesh":
        """Drop vertices no face refers to."""
        used, inv = torch.unique(self.faces, return_inverse=True)
        return self.select_vertices(used, inv.reshape(-1, 3))

    # -- serialization and interop ---------------------------------------
    def to_dict(self) -> Dict[str, np.ndarray]:
        d = {"vertices": self.vertices.cpu().numpy(), "faces": self.faces.cpu().numpy()}
        if self.normals is not None:
            d["normals"] = self.normals.cpu().numpy()
        if self.uvs is not None:
            d["uvs"] = self.uvs.cpu().numpy()
        for k, v in self.vertex_attrs.items():
            d[f"attr:{k}"] = v.cpu().numpy()
        return d

    @classmethod
    def from_dict(cls, d) -> "Mesh":
        attrs = {k[5:]: d[k] for k in d if k.startswith("attr:")}
        return cls(d["vertices"], d["faces"], d.get("normals"), d.get("uvs"), attrs)

    def save(self, path: str) -> None:
        """Lossless .npz dump, material and metadata included (use ``export_to_glb`` for interchange)."""
        import json

        d = {f"mesh/{k}": v for k, v in self.to_dict().items()}
        if self.material is not None:
            d.update({f"material/{k}": v for k, v in self.material.to_dict().items()})
        d["metadata"] = np.frombuffer(json.dumps(self.metadata, default=str).encode(), dtype=np.uint8)
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path: str) -> "Mesh":
        import json

        z = np.load(path)
        mesh = cls.from_dict({k[5:]: z[k] for k in z.files if k.startswith("mesh/")})
        mat = {k[9:]: z[k] for k in z.files if k.startswith("material/")}
        mesh.material = Material.from_dict(mat) if mat else None
        mesh.metadata = json.loads(z["metadata"].tobytes().decode()) if "metadata" in z.files else {}
        return mesh

    def to_trimesh(self):
        import trimesh

        return trimesh.Trimesh(self.vertices.cpu().numpy(), self.faces.cpu().numpy(), process=False)

    @classmethod
    def from_trimesh(cls, tm) -> "Mesh":
        return cls(np.asarray(tm.vertices), np.asarray(tm.faces))

    def __repr__(self) -> str:
        extra = "".join(f", {k}" for k in (["uvs"] if self.uvs is not None else []) + list(self.vertex_attrs))
        if self.material is not None:
            extra += f", material={list(self.material.to_dict())}"
        return f"Mesh(vertices={self.num_vertices}, faces={self.num_faces}{extra})"
