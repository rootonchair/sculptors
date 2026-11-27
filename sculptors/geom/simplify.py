"""QEM decimation: meshoptimizer when installed, a NumPy edge-collapse otherwise."""

from __future__ import annotations

import heapq
import warnings
from typing import Optional

import numpy as np
import torch

from ..core.mesh import Mesh


def _has_meshoptimizer() -> bool:
    try:
        import meshoptimizer  # noqa: F401

        return True
    except ImportError:
        return False


def _decimate_meshoptimizer(v: np.ndarray, f: np.ndarray, target: int, hard: bool) -> np.ndarray:
    import meshoptimizer as mo

    idx = np.ascontiguousarray(f.reshape(-1), dtype=np.uint32)
    pos = np.ascontiguousarray(v, dtype=np.float32)
    dst = np.zeros_like(idx)
    n = mo.simplify(dst, idx, pos, target_index_count=target * 3, target_error=1.0)
    out = dst[:n].reshape(-1, 3)
    if hard and out.shape[0] > target:
        # Topology-preserving collapse stalled above the budget: the sloppy pass ignores topology.
        dst = np.zeros_like(idx)
        n = mo.simplify_sloppy(dst, idx, pos, target_index_count=target * 3, target_error=1.0)
        out = dst[:n].reshape(-1, 3)
    return out.astype(np.int64)


def _decimate_numpy(v: np.ndarray, f: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """Garland-Heckbert edge collapse with a link-condition and normal-flip check."""
    v = v.astype(np.float64).copy()
    f = f.astype(np.int64).copy()
    nv = v.shape[0]
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1)
    n = n / np.maximum(area, 1e-20)[:, None]
    plane = np.concatenate([n, -(n * tri[:, 0]).sum(1, keepdims=True)], 1)
    kf = area[:, None, None] * plane[:, :, None] * plane[:, None, :]
    q = np.zeros((nv, 4, 4))
    for i in range(3):
        np.add.at(q, f[:, i], kf)

    vfaces = [set() for _ in range(nv)]
    for fi, (a, b, c) in enumerate(f):
        vfaces[a].add(fi), vfaces[b].add(fi), vfaces[c].add(fi)
    alive = np.ones(f.shape[0], bool)
    stamp = np.zeros(nv, np.int64)

    def neighbours(a):
        return {int(x) for fi in vfaces[a] for x in f[fi]} - {a}

    def cost(a, b):
        qs = q[a] + q[b]
        best = None
        for p in (v[a], v[b], (v[a] + v[b]) / 2):
            ph = np.append(p, 1.0)
            c = float(ph @ qs @ ph)
            if best is None or c < best[0]:
                best = (c, p)
        return best

    heap = []

    def push(a, b):
        a, b = (a, b) if a < b else (b, a)
        heapq.heappush(heap, (cost(a, b)[0], a, b, int(stamp[a]), int(stamp[b])))

    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    for a, b in e:
        push(int(a), int(b))

    nfaces = f.shape[0]
    while nfaces > target and heap:
        _, a, b, sa, sb = heapq.heappop(heap)
        if stamp[a] != sa or stamp[b] != sb:
            continue
        shared = vfaces[a] & vfaces[b]
        if not shared or len(neighbours(a) & neighbours(b)) != len(shared):
            continue  # stale edge, or the collapse would pinch the surface
        p = cost(a, b)[1]
        flips = False
        for fi in (vfaces[a] | vfaces[b]) - shared:
            old = v[f[fi]]
            new = old.copy()
            new[(f[fi] == a) | (f[fi] == b)] = p
            n0 = np.cross(old[1] - old[0], old[2] - old[0])
            n1 = np.cross(new[1] - new[0], new[2] - new[0])
            if n0 @ n1 <= 0.05 * np.linalg.norm(n0) * np.linalg.norm(n1):
                flips = True
                break
        if flips:
            continue
        for fi in shared:
            alive[fi] = False
            for x in f[fi]:
                vfaces[x].discard(fi)
        for fi in vfaces[b]:
            f[fi][f[fi] == b] = a
            vfaces[a].add(fi)
        vfaces[b] = set()
        v[a], q[a] = p, q[a] + q[b]
        stamp[a] += 1
        stamp[b] += 1
        nfaces -= len(shared)
        for x in neighbours(a):
            push(a, x)
    return v, f[alive]


def decimate(mesh: Mesh, face_count: int, hard_budget: bool = False, backend: Optional[str] = None) -> Mesh:
    """Reduce ``mesh`` towards ``face_count`` triangles with quadric error metrics.

    Topology-preserving collapse can stop above the target. ``hard_budget=True``
    guarantees ``num_faces <= face_count`` (meshoptimizer's sloppy pass; needs
    the meshoptimizer backend). ``backend``: ``"meshoptimizer"``, ``"numpy"`` or
    None for the fastest installed.
    """
    if mesh.num_faces <= face_count:
        return mesh
    backend = backend or ("meshoptimizer" if _has_meshoptimizer() else "numpy")
    v, f = mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy()
    if backend == "meshoptimizer":
        faces = torch.as_tensor(_decimate_meshoptimizer(v, f, face_count, hard_budget))
        # meshoptimizer keeps a subset of the original vertices, so attributes carry over.
        return Mesh(mesh.vertices.cpu(), faces, mesh.normals, mesh.uvs, mesh.vertex_attrs).compact().to(mesh.device)
    if backend != "numpy":
        raise ValueError(f"unknown decimation backend {backend!r}")
    if mesh.num_faces > 200_000:
        warnings.warn("NumPy QEM is slow above ~200k faces; install meshoptimizer for large meshes.", stacklevel=2)
    nv, nf = _decimate_numpy(v, f, face_count)
    out = Mesh(nv, nf).compact().to(mesh.device)
    if hard_budget and out.num_faces > face_count:
        warnings.warn(
            f"NumPy QEM stopped at {out.num_faces} faces (budget {face_count}); a hard budget needs meshoptimizer.", stacklevel=2
        )
    return out
