"""The non-neural steps of TriFlow, in voxel units of the fine grid.

Ports of the preprocessing (``triflow/utils/mesh_processing.py``) and of the reconstruction
(``triflow/utils/mesh_reconstruction.py``, ``triflow/utils/nvv.py``) of https://github.com/DerKleineLi/triflow.
The original calls MeshLib for the decimation, the remeshing, the signed distances and the projections, Open3D
for the voxelization and numba for the filter; these are written here with PyTorch, NumPy and SciPy.
"""

from __future__ import annotations

import heapq
from typing import Tuple

import numpy as np
import torch

from ...geom.sdf import _triangle_samples, closest_point_on_triangle


def pack_mesh(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """What the original's ``pack_trimesh`` does with trimesh: weld vertices equal to 5 decimals, drop repeated
    and degenerate triangles and unused vertices."""
    vertices, faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    _, first, inverse = np.unique(np.round(vertices, 5), axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)  # keep the welded vertices in their original order
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    vertices, faces = vertices[first[order]], rank[inverse.reshape(-1)][faces]
    _, unique_rows = np.unique(np.sort(faces, 1), axis=0, return_index=True)
    faces = faces[np.sort(unique_rows)]
    tri = vertices[faces]
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    distinct = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[distinct & (area2 > 1e-12)]
    used = np.zeros(len(vertices), dtype=bool)
    used[faces.reshape(-1)] = True
    remap = np.cumsum(used) - 1
    return vertices[used], remap[faces]


class SurfaceIndex:
    """Exact closest points of a triangle mesh.

    The triangles are sampled every ``spacing`` voxels, so every point of a triangle is within ``spacing`` of one of
    its own samples, and a triangle at distance ``d`` owns a sample within ``d + spacing``. ``closest`` uses that
    to know when the triangles of the nearest samples are enough."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, spacing: float = 0.5):
        from scipy.spatial import cKDTree

        self.vertices = torch.as_tensor(np.asarray(vertices), dtype=torch.float64)
        self.faces = torch.as_tensor(np.asarray(faces), dtype=torch.long)
        self.tri = self.vertices[self.faces]
        samples, self.owner = _triangle_samples(self.tri.float(), spacing)  # float32 is enough to find candidates
        self.tree = cKDTree(samples.numpy())
        self.spacing = spacing

    def _nearest_among(self, p: torch.Tensor, cand: torch.Tensor, valid: torch.Tensor):
        """For queries ``p`` (S, 3) and candidate triangles ``cand`` (S, K) where ``valid``: the closest point,
        its triangle and its distance."""
        t = self.tri[cand]
        q = closest_point_on_triangle(p[:, None, :], t[..., 0, :], t[..., 1, :], t[..., 2, :])
        d = (q - p[:, None, :]).norm(dim=-1).masked_fill(~valid, float("inf"))
        best, arg = d.min(1)
        rows = torch.arange(len(arg))
        return q[rows, arg], cand[rows, arg], best

    def closest(self, points: np.ndarray, max_distance: float = np.inf, k: int = 16, budget: int = 1 << 22
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Closest points (M, 3), their triangles (M,) and distances (M,); beyond ``max_distance`` the distance is
        ``inf`` and the triangle -1.

        A query looks at the triangles of its ``k`` nearest samples. A triangle closer than the best one found has
        a sample within that distance plus ``spacing``, so when the ``k``-th sample is farther than that the
        answer is exact; the queries for which it is not are asked again with four times as many samples."""
        points = np.asarray(points, dtype=np.float64)
        bound = max_distance + self.spacing if np.isfinite(max_distance) else np.inf
        out = torch.zeros(len(points), 3, dtype=torch.float64)
        face = torch.full((len(points),), -1, dtype=torch.long)
        dist = torch.full((len(points),), float("inf"), dtype=torch.float64)
        p_all = torch.as_tensor(points)
        rows = np.arange(len(points))
        while len(rows):
            k = min(k, len(self.owner))
            sample_dist, near = self.tree.query(points[rows], k=k, distance_upper_bound=bound, workers=torch.get_num_threads())
            sample_dist = torch.as_tensor(sample_dist.reshape(len(rows), k))
            near = torch.as_tensor(near.reshape(len(rows), k))
            found = torch.isfinite(sample_dist)
            cand = self.owner[near.clamp(max=len(self.owner) - 1)]
            step = max(1, budget // k)
            for s in range(0, len(rows), step):
                r = torch.as_tensor(rows[s:s + step])
                out[r], face[r], dist[r] = self._nearest_among(p_all[r], cand[s:s + step], found[s:s + step])
            # still open: the k-th sample is close enough to hide a closer triangle
            open_ = found[:, -1] & (sample_dist[:, -1] <= dist[torch.as_tensor(rows)] + self.spacing)
            if k >= len(self.owner):
                break
            rows, k = rows[open_.numpy()], k * 4
        far = ~(dist <= max_distance)
        face[far], dist[far] = -1, float("inf")
        return out.numpy(), face.numpy(), dist.numpy()

    def signed_distance(self, points: np.ndarray, max_distance: float) -> np.ndarray:
        """Signed distance within ``max_distance`` (``nan`` beyond it), negative inside: the sign of the direction to
        the point against the pseudonormal at its closest point (of the triangle, of the edge or of the vertex it
        lies on), as MeshLib signs distances."""
        closest, face, dist = self.closest(points, max_distance)
        hit = face >= 0
        out = np.full(len(points), np.nan)
        if not hit.any():
            return out
        f = torch.as_tensor(face[hit])
        tri = self.tri[f]
        c = torch.as_tensor(closest[hit])
        bary = _barycentric(c, tri)
        normal = self._pseudonormals(f, bary)
        side = ((torch.as_tensor(np.asarray(points)[hit]) - c) * normal).sum(1)
        out[hit] = np.where(side.numpy() < 0, -dist[hit], dist[hit])
        return out

    def _pseudonormals(self, f: torch.Tensor, bary: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
        if not hasattr(self, "_face_n"):
            cross = torch.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0], dim=-1)
            self._face_n = torch.nn.functional.normalize(cross, dim=-1)
            # vertices: angle-weighted face normals
            vn = torch.zeros_like(self.vertices)
            for j in range(3):
                a, b, c = self.tri[:, j], self.tri[:, (j + 1) % 3], self.tri[:, (j + 2) % 3]
                cos = (torch.nn.functional.normalize(b - a, dim=-1) * torch.nn.functional.normalize(c - a, dim=-1)).sum(-1)
                vn.index_add_(0, self.faces[:, j], self._face_n * torch.arccos(cos.clamp(-1, 1))[:, None])
            self._vertex_n = torch.nn.functional.normalize(vn, dim=-1)
            # edges: the sum of the normals of the triangles that share them
            e = torch.cat([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]])
            key = e.min(1).values * len(self.vertices) + e.max(1).values
            uniq, inv = torch.unique(key, return_inverse=True)
            en = torch.zeros(len(uniq), 3, dtype=torch.float64).index_add_(0, inv, self._face_n.repeat(3, 1))
            self._edge_n = torch.nn.functional.normalize(en, dim=-1)[inv].reshape(3, -1, 3)  # [edge j][face]
        n = self._face_n[f].clone()
        zero = bary < eps
        on_edge = zero.sum(1) == 1
        for j in range(3):  # bary j is zero: the point is on the edge opposite vertex j, i.e. edge (j+1, j+2)
            sel = on_edge & zero[:, j]
            n[sel] = self._edge_n[(j + 1) % 3][f[sel]]
        at_vertex = zero.sum(1) >= 2
        vid = self.faces[f][torch.arange(len(f)), bary.argmax(1)]
        n[at_vertex] = self._vertex_n[vid[at_vertex]]
        return n


def _barycentric(p: torch.Tensor, tri: torch.Tensor) -> torch.Tensor:
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    denom = (d00 * d11 - d01 * d01).clamp(min=1e-300)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    return torch.stack([1 - v - w, v, w], 1)


def split_long_edges(vertices: np.ndarray, faces: np.ndarray, max_length: float, max_rounds: int = 64
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split every edge of length `max_length` or more at its midpoint, until none is left.

    It stands in for MeshLib's `remesh` as TriFlow calls it (collapses blocked, no relaxation), which splits such
    edges one at a time, longest first, and flips edges around each new vertex. Here all long edges of a round are
    split at once (one, two or three per triangle) and no edges are flipped: the vertices lie on the input surface
    and the edges are as short, but the triangles are shaped differently.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    sq = max_length * max_length
    for _ in range(max_rounds):
        e = np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1)  # (T, 3, 2), edge j = (v_j, v_j+1)
        length = ((v[e[..., 0]] - v[e[..., 1]]) ** 2).sum(-1)
        split = length >= sq
        if not split.any():
            break
        key = np.minimum(e[..., 0], e[..., 1]) * len(v) + np.maximum(e[..., 0], e[..., 1])
        uniq, inv = np.unique(key[split], return_inverse=True)
        lo, hi = uniq // len(v), uniq % len(v)
        mid = len(v) + np.arange(len(uniq))
        v = np.concatenate([v, (v[lo] + v[hi]) / 2])
        m = np.full(e.shape[:2], -1, dtype=np.int64)
        m[split] = mid[inv]
        new = [f[~split.any(1)]]
        n = split.sum(1)
        # one split edge j: (v_j, m, v_j+2), (m, v_j+1, v_j+2)
        for j in range(3):
            sel = (n == 1) & split[:, j]
            a, b, c, mm = f[sel, j], f[sel, (j + 1) % 3], f[sel, (j + 2) % 3], m[sel, j]
            new += [np.stack([a, mm, c], 1), np.stack([mm, b, c], 1)]
        # two split edges j, j+1 (edge j+2 whole): corner at v_j+1 cut off, the rest halved along its shorter diagonal
        for j in range(3):
            sel = (n == 2) & ~split[:, (j + 2) % 3]
            a, b, c = f[sel, j], f[sel, (j + 1) % 3], f[sel, (j + 2) % 3]
            mab, mbc = m[sel, j], m[sel, (j + 1) % 3]
            new.append(np.stack([mab, b, mbc], 1))
            d1 = ((v[a] - v[mbc]) ** 2).sum(1) <= ((v[c] - v[mab]) ** 2).sum(1)
            new += [np.stack([a, mab, mbc], 1)[d1], np.stack([a, mbc, c], 1)[d1],
                    np.stack([a, mab, c], 1)[~d1], np.stack([mab, mbc, c], 1)[~d1]]
        # three: four triangles
        sel = n == 3
        a, b, c = f[sel, 0], f[sel, 1], f[sel, 2]
        mab, mbc, mca = m[sel, 0], m[sel, 1], m[sel, 2]
        new += [np.stack(t, 1) for t in ((a, mab, mca), (mab, b, mbc), (mca, mbc, c), (mab, mbc, mca))]
        f = np.concatenate(new)
    return v, f


def geodesic_bilateral_filter(coords: np.ndarray, values: np.ndarray, hops: int = 6, sigma_s: float = 1.0,
                              sigma_r: float = 1.0, chunk: int = 1 << 15) -> np.ndarray:
    """
    Bilateral filter of `values` (N, 3) over the voxels `coords` (N, 3), whose neighbourhood is every voxel within
    `hops` steps through face-adjacent voxels of the set: the weight is `exp(-(hops / (2 sigma_s^2) + |dv|^2 /
    (2 sigma_r^2)))`, with the hop count, not its square, as in the original's numba kernel.
    """
    from ...sparse.tensor import SparseTensor

    c = torch.as_tensor(np.round(coords), dtype=torch.int32)
    n = len(c)
    lo = c.min(0).values - hops - 1
    c4 = torch.cat([torch.zeros(n, 1, dtype=torch.int32), c - lo], 1)
    res = int(c4[:, 1:].max()) + hops + 2
    grid = SparseTensor(c4, torch.zeros(n, 0), res)
    steps = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=torch.int32)
    neighbours = torch.stack([grid.lookup(torch.cat([c4[:, :1], c4[:, 1:] + s], 1)) for s in steps], 1)  # (N, 6)
    vals = torch.as_tensor(np.asarray(values), dtype=torch.float64)
    s_denom, r_denom = 1.0 / (2.0 * sigma_s ** 2), 1.0 / (2.0 * sigma_r ** 2)
    out = torch.empty_like(vals)
    for start in range(0, n, chunk):
        roots = torch.arange(start, min(start + chunk, n))
        root_of, node, dist = roots, roots, torch.zeros(len(roots), dtype=torch.long)
        seen = torch.sort(roots * n + roots).values
        frontier_root, frontier = roots, roots
        all_root, all_node, all_dist = [root_of], [node], [dist]
        for d in range(1, hops + 1):
            nb = neighbours[frontier]  # (F, 6)
            r = frontier_root[:, None].expand_as(nb).reshape(-1)
            nb = nb.reshape(-1)
            ok = nb >= 0
            r, nb = r[ok], nb[ok]
            key = torch.unique(r * n + nb)
            pos = torch.searchsorted(seen, key).clamp(max=len(seen) - 1)
            key = key[seen[pos] != key]
            if not key.numel():
                break
            seen = torch.sort(torch.cat([seen, key])).values
            frontier_root, frontier = key // n, key % n
            all_root.append(frontier_root)
            all_node.append(frontier)
            all_dist.append(torch.full((len(key),), d, dtype=torch.long))
        r, nd, d = torch.cat(all_root), torch.cat(all_node), torch.cat(all_dist).double()
        dv = ((vals[r] - vals[nd]) ** 2).sum(1)
        w = torch.exp(-(d * s_denom + dv * r_denom))
        local = r - start
        total = torch.zeros(len(roots), dtype=torch.float64).index_add_(0, local, w)
        acc = torch.zeros(len(roots), 3, dtype=torch.float64).index_add_(0, local, vals[nd] * w[:, None])
        out[roots] = torch.where(total[:, None] > 1e-12, acc / total.clamp(min=1e-300)[:, None], vals[roots])
    return out.numpy()


def priority_watershed(vertices: np.ndarray, faces: np.ndarray, coords: np.ndarray, offsets: np.ndarray,
                       root_threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Group the vertices of a mesh around seed vertices, after the targets of a nearest-vertex field.

    Every voxel `coords` (N, 3) points to its target `coords + 0.5 + offsets` (voxel units). Voxels whose offset is
    at most `root_threshold` on every axis nominate their nearest mesh vertex as a seed; the groups then grow over
    the mesh edges, Dijkstra-like, by the distance between a vertex's target (that of its nearest voxel) and the
    target of the seed.

    Returns:
        `Tuple[np.ndarray, np.ndarray]`: The target of each vertex's seed (V, 3), and the seed of each vertex (V,),
        or -1 for vertices no group reaches. As in the original, those take the target of the last vertex.
    """
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree

    vertices = np.asarray(vertices, dtype=np.float64)
    num = len(vertices)
    centers = coords.astype(float) + 0.5
    voxel_target = centers + offsets
    _, nearest_voxel = cKDTree(centers).query(vertices, workers=torch.get_num_threads())
    ideal = voxel_target[nearest_voxel]
    small = np.all(np.abs(offsets) <= root_threshold, axis=1)
    _, seeds = cKDTree(vertices).query(voxel_target[small], workers=torch.get_num_threads())
    seeds = np.unique(seeds)

    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    adj = csr_matrix((np.ones(2 * len(e)), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))),
                     shape=(num, num))
    indptr, indices = adj.indptr, adj.indices

    root = np.full(num, -1, dtype=np.int64)
    root_pos = np.zeros((num, 3))
    root_pos[seeds] = ideal[seeds]
    heap = []
    for r in seeds.tolist():
        root[r] = r
        for v in indices[indptr[r]:indptr[r + 1]].tolist():
            heapq.heappush(heap, (float(np.linalg.norm(ideal[v] - root_pos[r])), v, r))
    ideal_list = ideal.tolist()
    while heap:
        _, u, r = heapq.heappop(heap)
        if root[u] != -1:
            continue
        root[u] = r
        rx, ry, rz = root_pos[r]
        for v in indices[indptr[u]:indptr[u + 1]].tolist():
            if root[v] == -1:
                x, y, z = ideal_list[v]
                heapq.heappush(heap, (((x - rx) ** 2 + (y - ry) ** 2 + (z - rz) ** 2) ** 0.5, v, r))
    return root_pos[root], root


def target_quadrics(targets: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(V, 10) quadrics `w |x - target|^2` in the order `[m11, m12, m13, m14, m22, m23, m24, m33, m34, m44]`."""
    q = np.zeros((len(targets), 10))
    q[:, 0] = q[:, 4] = q[:, 7] = weights
    q[:, 3], q[:, 6], q[:, 8] = -weights * targets[:, 0], -weights * targets[:, 1], -weights * targets[:, 2]
    q[:, 9] = weights * (targets ** 2).sum(1)
    return q


def coarse_children(coarse: np.ndarray, ratio: int) -> np.ndarray:
    """The `ratio^3` fine voxels of every coarse voxel (N, 3), child-major in x, then y, then z, as the original."""
    a = np.arange(ratio)
    d = np.stack(np.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3)
    return (coarse[:, None, :].astype(np.int64) * ratio + d[None]).reshape(-1, 3)

