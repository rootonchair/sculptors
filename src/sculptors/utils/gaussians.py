"""3D Gaussians: the output type of the image-to-3dgs pipelines."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Sequence

import torch

from .mesh import _as_tensor

SH_C0 = 0.28209479177387814  # the degree-0 spherical harmonic: colour = 0.5 + SH_C0 * features_dc


def quaternion_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The Hamilton product `a * b` of `(w, x, y, z)` quaternions, broadcast over the leading dimensions."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], dim=-1)


def _rotation_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """The unit `(w, x, y, z)` quaternion of a proper 3x3 rotation matrix."""
    m = [[float(v) for v in row] for row in matrix.double()]
    trace = m[0][0] + m[1][1] + m[2][2]
    # Shepperd's method: divide by the largest of the four candidates, so every case is well conditioned.
    if trace >= max(m[0][0], m[1][1], m[2][2]):
        s = 2 * math.sqrt(1 + trace)
        q = [s / 4, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s]
    elif m[0][0] >= m[1][1] and m[0][0] >= m[2][2]:
        s = 2 * math.sqrt(1 + m[0][0] - m[1][1] - m[2][2])
        q = [(m[2][1] - m[1][2]) / s, s / 4, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s]
    elif m[1][1] >= m[2][2]:
        s = 2 * math.sqrt(1 + m[1][1] - m[0][0] - m[2][2])
        q = [(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, s / 4, (m[1][2] + m[2][1]) / s]
    else:
        s = 2 * math.sqrt(1 + m[2][2] - m[0][0] - m[1][1])
        q = [(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, s / 4]
    return torch.tensor(q, dtype=torch.float64)


@dataclass
class Gaussians:
    """
    A set of 3D Gaussians (a splat): the type the `image-to-3dgs` pipelines return.

    The values are the activated ones, the ones renderers use: positions, scales as standard deviations, unit
    rotations and opacities in `[0, 1]`. The colour is the degree-0 spherical-harmonic coefficient, as in 3D
    Gaussian Splatting: `rgb = 0.5 + 0.28209479 * features_dc`. The pipelines return objects y up, inside
    `[-1, 1]^3`, facing +z, like the meshes of the `image-to-3d` pipelines.

    Args:
        xyz (`torch.Tensor` of shape `(num_gaussians, 3)`):
            The centres.
        features_dc (`torch.Tensor` of shape `(num_gaussians, 3)`):
            The degree-0 spherical-harmonic coefficients of the colour.
        scaling (`torch.Tensor` of shape `(num_gaussians, 3)`):
            The standard deviations along the Gaussians' own axes.
        rotation (`torch.Tensor` of shape `(num_gaussians, 4)`):
            Unit quaternions `(w, x, y, z)` turning the Gaussians' axes into the object's.
        opacity (`torch.Tensor` of shape `(num_gaussians,)`):
            The opacities, in `[0, 1]`.
        metadata (`Dict[str, Any]`, *optional*):
            Where the Gaussians came from: the pipeline, the repository, the settings of the call.

    Examples:

    ```py
    >>> import sculptors as sc

    >>> gaussians = pipe(image).gaussians[0]
    >>> len(gaussians), gaussians.bounds
    >>> sc.export_to_ply(gaussians, "object.ply")  # the 3D Gaussian Splatting layout viewers read
    ```
    """

    xyz: torch.Tensor
    features_dc: torch.Tensor
    scaling: torch.Tensor
    rotation: torch.Tensor
    opacity: torch.Tensor
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.xyz = _as_tensor(self.xyz, torch.float32).reshape(-1, 3)
        n, device = self.xyz.shape[0], self.xyz.device
        self.features_dc = _as_tensor(self.features_dc, torch.float32).reshape(n, 3).to(device)
        self.scaling = _as_tensor(self.scaling, torch.float32).reshape(n, 3).to(device)
        self.rotation = _as_tensor(self.rotation, torch.float32).reshape(n, 4).to(device)
        self.opacity = _as_tensor(self.opacity, torch.float32).reshape(n).to(device)

    def __len__(self) -> int:
        return self.xyz.shape[0]

    @property
    def num_gaussians(self) -> int:
        """
        `int`: The number of Gaussians.
        """
        return self.xyz.shape[0]

    @property
    def device(self) -> torch.device:
        """
        `torch.device`: The device of the tensors.
        """
        return self.xyz.device

    @property
    def bounds(self) -> torch.Tensor:
        """
        `torch.Tensor` of shape `(2, 3)`: The lowest and the highest centre along each axis.
        """
        return torch.stack([self.xyz.min(0).values, self.xyz.max(0).values])

    @property
    def colors(self) -> torch.Tensor:
        """
        `torch.Tensor` of shape `(num_gaussians, 3)`: The RGB colours, clamped to `[0, 1]`.
        """
        return (0.5 + SH_C0 * self.features_dc).clamp(0, 1)

    def to(self, device) -> "Gaussians":
        """
        Move the tensors to a device.

        Returns:
            [`Gaussians`]: A new object on `device`.
        """
        return Gaussians(self.xyz.to(device), self.features_dc.to(device), self.scaling.to(device), self.rotation.to(device),
                         self.opacity.to(device), dict(self.metadata))

    def transform(self, rotation: Sequence[Sequence[float]] = ((1, 0, 0), (0, 1, 0), (0, 0, 1)), scale: float = 1.0,
                  translation: Sequence[float] = (0, 0, 0)) -> "Gaussians":
        """
        Rotate, scale and translate the Gaussians: `x -> scale * R x + translation`. Their rotations turn with
        them and their scales grow with `scale`.

        Args:
            rotation (`Sequence[Sequence[float]]` or `torch.Tensor` of shape `(3, 3)`, *optional*):
                A proper rotation matrix (determinant 1).
            scale (`float`, *optional*, defaults to 1.0):
                A positive uniform scale.
            translation (`Sequence[float]`, *optional*):
                Added after the rotation and the scale.

        Returns:
            [`Gaussians`]: A new object.
        """
        matrix = torch.as_tensor(rotation, dtype=torch.float64)
        if abs(float(torch.det(matrix)) - 1) > 1e-6:
            raise ValueError("rotation must be a proper rotation matrix (determinant 1)")
        if scale <= 0:
            raise ValueError("scale must be positive")
        q = _rotation_quaternion(matrix).to(self.device, torch.float32)
        xyz = scale * self.xyz @ matrix.to(self.device, torch.float32).T + torch.as_tensor(translation, dtype=torch.float32, device=self.device)
        return Gaussians(xyz, self.features_dc.clone(), self.scaling * scale, quaternion_multiply(q, self.rotation),
                         self.opacity.clone(), dict(self.metadata))
