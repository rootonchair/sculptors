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
    """
    PBR textures of a mesh, addressed by the mesh's `uvs`.

    Each map is a float tensor of shape `(height, width, channels)` in `[0, 1]`. Row 0 is `v = 0`, the glTF
    convention. A map that is `None` is absent.

    Args:
        base_color (`torch.Tensor` of shape `(height, width, 3)`, *optional*):
            The base colour.
        metallic (`torch.Tensor` of shape `(height, width, 1)`, *optional*):
            The metallic factor.
        roughness (`torch.Tensor` of shape `(height, width, 1)`, *optional*):
            The roughness factor.
        alpha (`torch.Tensor` of shape `(height, width, 1)`, *optional*):
            The opacity.
    """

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
    """
    A triangle mesh: the type every pipeline accepts and returns. A textured mesh is a mesh with a `material`.

    The tensors may live on any device; [`~Mesh.to`] moves them together. Inputs given as arrays or lists are
    converted to tensors.

    Args:
        vertices (`torch.Tensor` of shape `(num_vertices, 3)`):
            The vertex positions, in float32.
        faces (`torch.Tensor` of shape `(num_faces, 3)`):
            The vertex indices of each triangle, in int64.
        normals (`torch.Tensor` of shape `(num_vertices, 3)`, *optional*):
            The vertex normals.
        uvs (`torch.Tensor` of shape `(num_vertices, 2)`, *optional*):
            The texture coordinates of each vertex. `v = 0` is the first row of a texture, the glTF convention.
            A vertex on a UV seam appears once per side.
        vertex_attrs (`Dict[str, torch.Tensor]`, *optional*):
            Further per-vertex attributes, for example `"color"`.
        material ([`Material`], *optional*):
            The PBR textures addressed by `uvs`. It follows the mesh through operations that keep the UVs and
            is dropped by those that change the faces.
        metadata (`Dict[str, Any]`, *optional*):
            Where the mesh came from: the pipeline, the repository, the settings of the call. [`export_to_glb`]
            writes it into the file.

    Examples:

    ```py
    >>> import sculptors as sc

    >>> mesh = sc.load_mesh("model.obj")
    >>> mesh.num_vertices, mesh.num_faces, mesh.bounds
    >>> mesh = mesh.to("cuda")
    >>> sc.export_to_glb(mesh, "model.glb")
    ```
    """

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
        """
        `int`: The number of vertices.
        """

        return self.vertices.shape[0]

    @property
    def num_faces(self) -> int:
        """
        `int`: The number of triangles.
        """

        return self.faces.shape[0]

    @property
    def device(self) -> torch.device:
        """
        `torch.device`: The device of the vertices.
        """

        return self.vertices.device

    @property
    def bounds(self) -> torch.Tensor:
        """
        `torch.Tensor` of shape `(2, 3)`: The minimum and the maximum corner of the bounding box.
        """
        if self.num_vertices == 0:
            return torch.zeros(2, 3)
        return torch.stack([self.vertices.min(0).values, self.vertices.max(0).values])

    def to(self, device) -> "Mesh":
        """
        Move the mesh, its attributes and its material to a device.

        Args:
            device (`str` or `torch.device`):
                The target device.

        Returns:
            [`Mesh`]: A new mesh on `device`.
        """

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
        """
        Returns:
            [`Mesh`]: A copy whose geometry tensors are independent of this mesh's. The material is shared.
        """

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
        """
        Args:
            normalize (`bool`, *optional*, defaults to `True`):
                Whether to return unit normals. `False` returns the cross products, whose length is twice the area.

        Returns:
            `torch.Tensor` of shape `(num_faces, 3)`: The normal of each triangle.
        """

        v = self.vertices[self.faces]
        n = torch.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], dim=-1)
        return torch.nn.functional.normalize(n, dim=-1) if normalize else n

    def face_areas(self) -> torch.Tensor:
        """
        Returns:
            `torch.Tensor` of shape `(num_faces,)`: The area of each triangle.
        """

        return self.face_normals(normalize=False).norm(dim=-1) * 0.5

    def vertex_normals(self) -> torch.Tensor:
        """
        Returns:
            `torch.Tensor` of shape `(num_vertices, 3)`: Unit vertex normals, averaged over the incident triangles
            with their areas as weights.
        """
        fn = self.face_normals(normalize=False)
        vn = torch.zeros_like(self.vertices)
        for i in range(3):
            vn.index_add_(0, self.faces[:, i], fn)
        return torch.nn.functional.normalize(vn, dim=-1)

    def transformed(self, scale: float | torch.Tensor = 1.0, offset=0.0) -> "Mesh":
        """
        Scale and translate the mesh.

        Args:
            scale (`float` or `torch.Tensor`, *optional*, defaults to 1.0):
                The factor the vertices are multiplied by.
            offset (`float` or array-like of 3 floats, *optional*, defaults to 0.0):
                The translation added after scaling.

        Returns:
            [`Mesh`]: A copy with `vertices * scale + offset`.
        """
        out = self.clone()
        out.vertices = out.vertices * scale + torch.as_tensor(offset, dtype=torch.float32, device=self.device)
        return out

    def select_vertices(self, index: torch.Tensor, faces: torch.Tensor) -> "Mesh":
        """
        Build a mesh from a selection of this mesh's vertices and new faces. The per-vertex attributes follow, and
        the material is kept when the mesh has UVs, since they still address it.

        Args:
            index (`torch.Tensor` of shape `(num_new_vertices,)`):
                For each vertex of the new mesh, the index of the vertex of this mesh it copies.
            faces (`torch.Tensor` of shape `(num_new_faces, 3)`):
                The faces of the new mesh, indexing its own vertices.

        Returns:
            [`Mesh`]: The new mesh.
        """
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
        """
        Returns:
            [`Mesh`]: A mesh without the vertices that no face refers to.
        """
        used, inv = torch.unique(self.faces, return_inverse=True)
        return self.select_vertices(used, inv.reshape(-1, 3))

    # -- serialization and interop ---------------------------------------
    def to_dict(self) -> Dict[str, np.ndarray]:
        """
        Returns:
            `Dict[str, np.ndarray]`: The geometry and the per-vertex attributes as arrays. The material and the
            metadata are not included; [`~Mesh.save`] writes everything.
        """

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
        """
        Args:
            d (`Dict[str, np.ndarray]`):
                A dict as returned by [`~Mesh.to_dict`].

        Returns:
            [`Mesh`]
        """

        attrs = {k[5:]: d[k] for k in d if k.startswith("attr:")}
        return cls(d["vertices"], d["faces"], d.get("normals"), d.get("uvs"), attrs)

    def save(self, path: str) -> None:
        """
        Write the mesh, its material and its metadata to one `.npz` file, without loss. Use [`export_to_glb`] for
        interchange with other software.

        Args:
            path (`str`):
                The file to write.
        """
        import json

        d = {f"mesh/{k}": v for k, v in self.to_dict().items()}
        if self.material is not None:
            d.update({f"material/{k}": v for k, v in self.material.to_dict().items()})
        d["metadata"] = np.frombuffer(json.dumps(self.metadata, default=str).encode(), dtype=np.uint8)
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path: str) -> "Mesh":
        """
        Read a mesh written by [`~Mesh.save`].

        Args:
            path (`str`):
                The `.npz` file.

        Returns:
            [`Mesh`]: The mesh, with its material and metadata.
        """

        import json

        z = np.load(path)
        mesh = cls.from_dict({k[5:]: z[k] for k in z.files if k.startswith("mesh/")})
        mat = {k[9:]: z[k] for k in z.files if k.startswith("material/")}
        mesh.material = Material.from_dict(mat) if mat else None
        mesh.metadata = json.loads(z["metadata"].tobytes().decode()) if "metadata" in z.files else {}
        return mesh

    def to_trimesh(self):
        """
        Returns:
            `trimesh.Trimesh`: The geometry as a trimesh object. Needs the `trimesh` package.
        """

        import trimesh

        return trimesh.Trimesh(self.vertices.cpu().numpy(), self.faces.cpu().numpy(), process=False)

    @classmethod
    def from_trimesh(cls, tm) -> "Mesh":
        """
        Args:
            tm (`trimesh.Trimesh`):
                A trimesh object. Its vertices and faces are read.

        Returns:
            [`Mesh`]
        """

        return cls(np.asarray(tm.vertices), np.asarray(tm.faces))

    def __repr__(self) -> str:
        extra = "".join(f", {k}" for k in (["uvs"] if self.uvs is not None else []) + list(self.vertex_attrs))
        if self.material is not None:
            extra += f", material={list(self.material.to_dict())}"
        return f"Mesh(vertices={self.num_vertices}, faces={self.num_faces}{extra})"
