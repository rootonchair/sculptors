"""QEM decimation: meshoptimizer when installed, a NumPy edge-collapse otherwise."""

from __future__ import annotations

import heapq
from typing import List, Optional, Sequence

import numpy as np
import torch

from ..utils.mesh import Mesh
from ..utils import logging

logger = logging.get_logger(__name__)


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


def _has_fast_simplification() -> bool:
    try:
        import fast_simplification  # noqa: F401

        return True
    except ImportError:
        return False


def _has_pyfqmr() -> bool:
    try:
        import pyfqmr  # noqa: F401

        return True
    except ImportError:
        return False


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


def _cluster(mesh: Mesh, cells: int) -> Mesh:
    """Merge the vertices that share a cell of a ``cells``-wide grid over the bounding box into their mean."""
    v = mesh.vertices
    lo = v.min(0).values
    extent = (v.max(0).values - lo).max().clamp(min=1e-12)
    cell = ((v - lo) / extent * cells).long().clamp_(max=cells - 1)
    key = (cell[:, 0] * cells + cell[:, 1]) * cells + cell[:, 2]
    uniq, inv = torch.unique(key, return_inverse=True)
    count = torch.zeros(uniq.numel(), device=v.device).index_add_(0, inv, torch.ones_like(v[:, 0]))
    verts = torch.zeros(uniq.numel(), 3, device=v.device).index_add_(0, inv, v) / count[:, None]
    f = inv[mesh.faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    # Faces that now share their three vertices: a pair facing opposite ways is a flattened fold and goes
    # entirely; otherwise one face of the majority orientation stays.
    srt, perm = torch.sort(f, 1)
    even = ((perm[:, 0] < perm[:, 1]).long() + (perm[:, 1] < perm[:, 2]).long() + (perm[:, 0] < perm[:, 2]).long()) % 2 == 1
    sign = even.long() * 2 - 1
    _, group = torch.unique(srt, dim=0, return_inverse=True)
    net = torch.zeros(int(group.max()) + 1 if f.shape[0] else 0, dtype=torch.long, device=f.device).index_add_(0, group, sign)
    candidate = (sign * net[group] > 0).nonzero().squeeze(1)
    first = torch.full_like(net, f.shape[0]).scatter_reduce_(0, group[candidate], candidate, reduce="amin")
    return Mesh(verts, f[first[first < f.shape[0]].sort().values]).compact()


def cluster_decimate(mesh: Mesh, face_count: int) -> Mesh:
    """
    Reduce a mesh to at most a number of triangles by merging the vertices inside each cell of a grid.

    It is linear in the size of the mesh and needs no dependency, so it handles meshes of millions of
    triangles. It is less faithful than quadric collapse: it breaks thin parts and can leave non-manifold
    edges. The finest grid whose result fits the budget is found by bisection.

    Args:
        mesh ([`Mesh`]):
            The mesh.
        face_count (`int`):
            The maximum number of triangles.

    Returns:
        [`Mesh`]: The simplified mesh. Per-vertex attributes are dropped.
    """
    if mesh.num_faces <= face_count:
        return mesh
    lo, hi, best = 2, 4096, None
    guess = int(max(2, min(4096, (face_count / 4) ** 0.5)))  # a closed surface crossing c^2 cells has about 4 c^2 triangles
    while lo <= hi:
        out = _cluster(mesh, guess)
        if out.num_faces <= face_count:
            best, lo = out, guess + 1
            if out.num_faces > 0.9 * face_count:
                break
        else:
            hi = guess - 1
        guess = (lo + hi) // 2
    return best if best is not None else _cluster(mesh, 2)


def decimate(mesh: Mesh, face_count: int, hard_budget: bool = False, backend: Optional[str] = None) -> Mesh:
    """
    Reduce a mesh towards a number of triangles by quadric edge collapse.

    The collapse keeps the topology, so it can stop above the target. It also needs a mesh without open borders
    or non-manifold edges to get far below its starting count; [`~geom.watertight`] makes one.

    Args:
        mesh ([`Mesh`]):
            The mesh. A mesh with at most `face_count` triangles is returned unchanged.
        face_count (`int`):
            The target number of triangles.
        hard_budget (`bool`, *optional*, defaults to `False`):
            Guarantee `num_faces <= face_count` with meshoptimizer's pass that ignores topology. Needs the
            meshoptimizer backend.
        backend (`str`, *optional*):
            `"meshoptimizer"`, `"pyfqmr"`, `"fast_simplification"`, `"numpy"` (a slow reference implementation,
            practical up to about 200,000 triangles) or `"cluster"` ([`~geom.cluster_decimate`]). By default
            meshoptimizer when it is installed; otherwise pyfqmr, a base dependency, for meshes of more than
            100,000 triangles, and the NumPy implementation below that. With pyfqmr, meshes of more than 8
            million triangles go through a clustering pass first, and clustering finishes the job when the
            collapse stops more than 10% above the target.

    Returns:
        [`Mesh`]: The simplified mesh on the device of the input. Per-vertex attributes, UVs and the material
        are kept only by the meshoptimizer backend, which keeps a subset of the original vertices.
    """
    if mesh.num_faces <= face_count:
        return mesh
    if backend == "cluster":
        return cluster_decimate(mesh, face_count)
    if backend is None and not _has_meshoptimizer() and mesh.num_faces > 100_000:
        # these two are fast but, unlike the NumPy collapse, can leave a few non-manifold edges on a closed mesh
        backend = "pyfqmr" if _has_pyfqmr() else "fast_simplification" if _has_fast_simplification() else None
    if backend in ("pyfqmr", "fast_simplification"):
        device = mesh.device
        coarse = max(4 * face_count, 4_000_000)
        if mesh.num_faces > 2 * coarse:  # clustering first keeps the collapse to seconds
            mesh = cluster_decimate(mesh, coarse)
        v, f = mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy().astype(np.int32)
        if backend == "pyfqmr":  # the same collapse, and it may move open borders
            import pyfqmr

            simplifier = pyfqmr.Simplify()
            simplifier.setMesh(v.astype(np.float64), f)
            simplifier.simplify_mesh(target_count=face_count, aggressiveness=7, preserve_border=False, verbose=False)
            nv, nf = simplifier.getMesh()[:2]
        else:
            import fast_simplification

            nv, nf = fast_simplification.simplify(v.astype(np.float32), f, target_count=face_count)
        out = Mesh(nv, nf.astype(np.int64)).compact().to(device)
        # the collapse does not move open borders, so a mesh full of them stops far above the target
        return cluster_decimate(out, face_count) if out.num_faces > 1.1 * face_count else out
    if backend is None and not _has_meshoptimizer():
        if mesh.num_faces > max(2 * face_count, 100_000):
            mesh = cluster_decimate(mesh, max(2 * face_count, 100_000))
        if mesh.num_faces > 200_000:  # NumPy QEM would take minutes: finish with clustering
            logger.warning("no edge-collapse simplifier could be imported (pyfqmr, fast-simplification or meshoptimizer): the "
                          "mesh is simplified by vertex clustering, which tears holes into it. pip install pyfqmr")
            return cluster_decimate(mesh, face_count)
    backend = backend or ("meshoptimizer" if _has_meshoptimizer() else "numpy")
    v, f = mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy()
    if backend == "meshoptimizer":
        faces = torch.as_tensor(_decimate_meshoptimizer(v, f, face_count, hard_budget))
        # meshoptimizer keeps a subset of the original vertices, so attributes carry over.
        return Mesh(mesh.vertices.cpu(), faces, mesh.normals, mesh.uvs, mesh.vertex_attrs).compact().to(mesh.device)
    if backend != "numpy":
        raise ValueError(f"unknown decimation backend {backend!r}")
    if mesh.num_faces > 200_000:
        logger.warning("NumPy QEM is slow above ~200k faces; install meshoptimizer for large meshes.")
    nv, nf = _decimate_numpy(v, f, face_count)
    out = Mesh(nv, nf).compact().to(mesh.device)
    if hard_budget and out.num_faces > face_count:
        logger.warning(
            f"NumPy QEM stopped at {out.num_faces} faces (budget {face_count}); a hard budget needs meshoptimizer.")
    return out


def build_lods(mesh: Mesh, ratios: Sequence[float] = (1.0, 0.5, 0.25, 0.125), hard_budget: bool = False) -> List[Mesh]:
    """Level-of-detail chain: one mesh per ratio of the original face count, each decimated from the previous one."""
    lods, current = [], mesh
    for ratio in ratios:
        target = max(4, int(round(mesh.num_faces * ratio)))
        current = decimate(current, target, hard_budget=hard_budget) if target < current.num_faces else current
        lods.append(current)
    return lods
