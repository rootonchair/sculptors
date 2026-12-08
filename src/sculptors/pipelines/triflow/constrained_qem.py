"""Constrained quadric edge collapse: TriFlow's mesh simplification.

A Python port of ``Simplify.h`` from TriFlow's fork of pyfqmr (https://github.com/DerKleineLi/pyfqmr-triflow, MIT;
Fast Quadric Mesh Simplification by Sven Forstmann, MIT). The fork adds to the classic algorithm:

- per-vertex quadrics supplied by the caller, added when solving for a collapse position but not when measuring
  the error that orders the collapses;
- area-weighted quadrics and an error normalised by the area around the edge;
- per-edge borders, with a quadric that pins border edges to their plane;
- target groups: every vertex can belong to the group of a seed vertex. Collapses only move towards a group, and
  towards its seed inside it; an edge between two groups collapses only when shorter than ``min_edge_length``; and
  no collapse may split the members of a group around a vertex;
- a check that refuses collapses that would pinch the surface into two fans.

The port follows the C++ step for step, in the same order, so it collapses the same edges; it is much slower.
When the fork itself is installed (``pip install git+https://github.com/DerKleineLi/pyfqmr-triflow``),
``simplify_constrained`` uses it instead.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

BORDER_WEIGHT = 1000.0


def _plane(n: np.ndarray, d: np.ndarray) -> np.ndarray:
    """(..., 10) quadrics of the planes ``n . x + d = 0``, as the upper triangle of the 4x4 matrix."""
    a, b, c = n[..., 0], n[..., 1], n[..., 2]
    return np.stack([a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d], -1)


def _det(m, a11, a12, a13, a21, a22, a23, a31, a32, a33) -> float:
    return (m[a11] * m[a22] * m[a33] + m[a13] * m[a21] * m[a32] + m[a12] * m[a23] * m[a31]
            - m[a13] * m[a22] * m[a31] - m[a11] * m[a23] * m[a32] - m[a12] * m[a21] * m[a33])


def _vertex_error(q, x: float, y: float, z: float) -> float:
    return (q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x + q[4] * y * y
            + 2 * q[5] * y * z + 2 * q[6] * y + q[7] * z * z + 2 * q[8] * z + q[9])


class _Simplifier:
    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.p = [list(map(float, v)) for v in np.asarray(vertices, dtype=np.float64)]
        self.tv = [list(map(int, f)) for f in np.asarray(faces, dtype=np.int64)]
        n = len(self.p)
        self.q = [[0.0] * 10 for _ in range(n)]
        self.cq: Optional[list] = None
        self.area = [0.0] * n
        self.vborder = [0] * n
        self.tid = [-1] * n
        self.tstart, self.tcount = [0] * n, [0] * n
        t = len(self.tv)
        self.err = [[0.0] * 4 for _ in range(t)]
        self.deleted, self.dirty = [0] * t, [0] * t
        self.tborder = [[0, 0, 0] for _ in range(t)]
        self.refs_tid: list = []
        self.refs_tvertex: list = []

    # -- errors ---------------------------------------------------------------------------------------------------
    def calculate_error(self, a: int, b: int) -> Tuple[float, Tuple[float, float, float]]:
        qa, qb = self.q[a], self.q[b]
        q_geom = [qa[i] + qb[i] for i in range(10)]
        if self.cq is not None:
            ca, cb = self.cq[a], self.cq[b]
            q = [q_geom[i] + ca[i] + cb[i] for i in range(10)]
        else:
            q = q_geom
        det = _det(q, 0, 1, 2, 1, 4, 5, 2, 5, 7)
        fallback = det < 1e-6
        p1, p2 = self.p[a], self.p[b]
        if not fallback:
            px = -1 / det * _det(q, 1, 2, 3, 4, 5, 6, 5, 7, 8)
            py = 1 / det * _det(q, 0, 2, 3, 1, 5, 6, 2, 7, 8)
            pz = -1 / det * _det(q, 0, 1, 3, 1, 4, 6, 2, 5, 8)
            mx, my, mz = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2, (p1[2] + p2[2]) / 2
            edge = ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2) ** 0.5
            if ((px - mx) ** 2 + (py - my) ** 2 + (pz - mz) ** 2) ** 0.5 > edge * 2.0:
                fallback = True
            else:
                p = (px, py, pz)
        if fallback:
            p = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2, (p1[2] + p2[2]) / 2)
            best = _vertex_error(q, *p)
            e1, e2 = _vertex_error(q, *p1), _vertex_error(q, *p2)
            if e1 < best:
                p, best = tuple(p1), e1
            if e2 < best:
                p = tuple(p2)
        return _vertex_error(q_geom, *p) / (self.area[a] + self.area[b] + 1e-6), p

    def _edge_errors(self, i: int) -> None:
        v, e = self.tv[i], self.err[i]
        e[0] = self.calculate_error(v[0], v[1])[0]
        e[1] = self.calculate_error(v[1], v[2])[0]
        e[2] = self.calculate_error(v[2], v[0])[0]
        e[3] = min(e[0], e[1], e[2])

    # -- the mesh structure -----------------------------------------------------------------------------------------
    def update_mesh(self, iteration: int, custom: Optional[np.ndarray]) -> None:
        if iteration > 0:  # compact triangles
            keep = [i for i in range(len(self.tv)) if not self.deleted[i]]
            self.tv = [self.tv[i] for i in keep]
            self.err = [self.err[i] for i in keep]
            self.dirty = [self.dirty[i] for i in keep]
            self.tborder = [self.tborder[i] for i in keep]
            self.deleted = [0] * len(keep)
        faces = np.asarray(self.tv, dtype=np.int64).reshape(-1, 3)
        n = len(self.p)
        counts = np.bincount(faces.reshape(-1), minlength=n)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        corner = faces.reshape(-1)
        order = np.argsort(corner, kind="stable")  # refs grouped by vertex, triangles in order within a vertex
        self.refs_tid = (order // 3).tolist()
        self.refs_tvertex = (order % 3).tolist()
        self.tstart, self.tcount = starts.tolist(), counts.tolist()
        if iteration == 0:
            self._init_borders(faces)
            self._init_quadrics(faces, custom)

    def _init_borders(self, faces: np.ndarray) -> None:
        """A vertex is a border vertex when it shares exactly one triangle with a neighbour; that edge is a border edge."""
        e0 = faces.reshape(-1)
        e1 = faces[:, [1, 2, 0]].reshape(-1)
        lo, hi = np.minimum(e0, e1), np.maximum(e0, e1)
        n = len(self.p)
        key = lo * n + hi
        _, inverse, count = np.unique(key, return_inverse=True, return_counts=True)
        once = (count[inverse] == 1).reshape(-1, 3)
        self.tborder = once.astype(int).tolist()
        border = np.zeros(n, dtype=int)
        border[e0[once.reshape(-1)]] = 1
        border[e1[once.reshape(-1)]] = 1
        self.vborder = border.tolist()

    def _init_quadrics(self, faces: np.ndarray, custom: Optional[np.ndarray]) -> None:
        p = np.asarray(self.p, dtype=np.float64)
        n_vertices = len(self.p)
        tri = p[faces]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        length = np.linalg.norm(normal, axis=1)
        area = length * 0.5
        unit = normal / np.where(length > 0, length, 1.0)[:, None]  # vec3f::normalize leaves a zero vector alone
        q = np.zeros((n_vertices, 10))
        plane = _plane(unit, -(unit * tri[:, 0]).sum(1))
        border = np.asarray(self.tborder, dtype=bool)
        for j in range(3):
            np.add.at(q, faces[:, j], plane)
            sel = border[:, j]
            if sel.any():
                edge = tri[sel, (j + 1) % 3] - tri[sel, j]
                edge = edge / np.maximum(np.linalg.norm(edge, axis=1, keepdims=True), 1e-300) * (np.linalg.norm(edge, axis=1, keepdims=True) > 0)
                nb = np.cross(unit[sel], edge)
                nbl = np.linalg.norm(nb, axis=1, keepdims=True)
                nb = np.where(nbl > 0, nb / np.where(nbl > 0, nbl, 1.0), nb)
                d = (-(nb * tri[sel, j]).sum(1)).astype(np.float32).astype(np.float64)  # a float in the original
                qb = _plane(nb, d) * BORDER_WEIGHT
                np.add.at(q, faces[sel, j], qb)
                np.add.at(q, faces[sel, (j + 1) % 3], qb)
        vertex_area = np.zeros(n_vertices)
        for j in range(3):
            np.add.at(vertex_area, faces[:, j], area)
        scale = np.where(vertex_area > 0, vertex_area, 1.0)[:, None]
        self.q = (q * scale).tolist()
        self.area = vertex_area.tolist()
        if custom is not None:
            self.cq = (np.asarray(custom, dtype=np.float64).reshape(n_vertices, 10) * scale).tolist()
        for i in range(len(self.tv)):
            self._edge_errors(i)

    # -- one collapse -----------------------------------------------------------------------------------------------
    def _ring(self, v: int):
        s = self.tstart[v]
        return range(s, s + self.tcount[v])

    def _group_split(self, i1: int) -> bool:
        """Whether the members of ``i1``'s group around ``i1`` fall apart into several runs."""
        target = self.tid[i1]
        parent: dict = {}

        def root(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for r in self._ring(i1):
            t = self.refs_tid[r]
            if self.deleted[t]:
                continue
            others = [v for v in self.tv[t] if v != i1]
            members = [v for v in others[:2] if self.tid[v] == target]
            for m in members:
                parent.setdefault(m, m)
            if len(members) == 2:
                ra, rb = root(members[0]), root(members[1])
                if ra != rb:
                    parent[ra] = rb
        roots = {root(m) for m in parent}
        return len(roots) > 1

    def _pinch(self, i0: int, i1: int) -> bool:
        """Whether a vertex next to both ends, but on no triangle of the edge, would pinch the surface."""
        safe: dict = {}
        for r in self._ring(i0):
            t = self.refs_tid[r]
            if self.deleted[t]:
                continue
            tv = self.tv[t]
            shares = i1 in tv
            for v in tv:
                if v == i0 or v == i1:
                    continue
                if v not in safe:
                    safe[v] = shares
                elif shares:
                    safe[v] = True
        for r in self._ring(i1):
            t = self.refs_tid[r]
            if self.deleted[t]:
                continue
            for v in self.tv[t]:
                if v != i0 and v != i1 and v in safe and not safe[v]:
                    return True
        return False

    def _deleted_flags(self, v: int, other: int) -> list:
        """For each triangle around ``v``: 1 when it holds the edge to ``other`` (and disappears), else 0."""
        flags = []
        for r in self._ring(v):
            t = self.refs_tid[r]
            if self.deleted[t]:
                flags.append(0)
                continue
            tv = self.tv[t]
            s = self.refs_tvertex[r]
            flags.append(1 if tv[(s + 1) % 3] == other or tv[(s + 2) % 3] == other else 0)
        return flags

    def _update_triangles(self, i0: int, v: int, deleted: list) -> int:
        removed = 0
        for k, r in enumerate(self._ring(v)):
            t = self.refs_tid[r]
            if self.deleted[t]:
                continue
            if deleted[k]:
                self.deleted[t] = 1
                removed += 1
                continue
            self.tv[t][self.refs_tvertex[r]] = i0
            self.dirty[t] = 1
            self._edge_errors(t)
            self.refs_tid.append(t)
            self.refs_tvertex.append(self.refs_tvertex[r])
        return removed

    def _propagate_borders(self, i0: int, i1: int, deleted0: list, deleted1: list) -> None:
        anchors = []
        for k, r in enumerate(self._ring(i1)):
            t = self.refs_tid[r]
            if self.deleted[t] or not deleted1[k]:
                continue
            tv = self.tv[t]
            for m in range(3):
                if not self.tborder[t][m]:
                    continue
                va, vb = tv[m], tv[(m + 1) % 3]
                other = vb if va == i1 else (va if vb == i1 else -1)
                if other == -1 or other == i0:
                    continue
                anchors.append(other)
        if not anchors:
            return
        for k, r in enumerate(self._ring(i0)):
            t = self.refs_tid[r]
            if self.deleted[t] or deleted0[k]:
                continue
            tv = self.tv[t]
            for m in range(3):
                va, vb = tv[m], tv[(m + 1) % 3]
                other = vb if va == i0 else (va if vb == i0 else -1)
                if other != -1 and other in anchors:
                    self.tborder[t][m] = 1

    def try_collapse(self, t: int, j: int, groups: bool, min_edge_length: float, edge_filter=None, endpoints: bool = False) -> int:
        """Collapse edge ``j`` of triangle ``t`` if the rules allow; return the number of removed triangles, or -1.
        ``edge_filter(p0, p1)`` can refuse an edge; ``endpoints`` keeps the end with the smaller error instead of
        solving for the best position."""
        tv = self.tv[t]
        i0, i1 = tv[j], tv[(j + 1) % 3]
        if groups:
            t0, t1 = self.tid[i0], self.tid[i1]
            if t0 != -1 and t1 == -1:
                return -1  # only towards a group
            if t0 != i0 and t1 == i1:
                return -1  # only towards a seed
        if self.vborder[i0] and self.vborder[i1] and not self.tborder[t][j]:
            return -1
        p0, p1 = self.p[i0], self.p[i1]
        if edge_filter is not None and not edge_filter(p0, p1):
            return -1
        if groups and self.tid[i0] != self.tid[i1] and self.tid[i0] != -1 and self.tid[i1] != -1:
            if ((p0[0] - p1[0]) ** 2 + (p0[1] - p1[1]) ** 2 + (p0[2] - p1[2]) ** 2) ** 0.5 > min_edge_length:
                return -1
            if self._group_split(i1):
                return -1
        if self._pinch(i0, i1):
            return -1
        if endpoints:
            q = [a + b for a, b in zip(self.q[i0], self.q[i1])]
            p = tuple(p1) if _vertex_error(q, *p1) < _vertex_error(q, *p0) else tuple(p0)
        else:
            p = self.calculate_error(i0, i1)[1]
        deleted0 = self._deleted_flags(i0, i1)
        deleted1 = self._deleted_flags(i1, i0)
        self.p[i0] = list(p)
        q0, q1 = self.q[i0], self.q[i1]
        self.q[i0] = [q0[i] + q1[i] for i in range(10)]
        if self.cq is not None:
            c0, c1 = self.cq[i0], self.cq[i1]
            self.cq[i0] = [c0[i] + c1[i] for i in range(10)]
        self.area[i0] += self.area[i1]
        if groups and self.tid[i1] == i1:
            self.tid = [i0 if x == i1 else x for x in self.tid]
        was0, was1 = self.vborder[i0], self.vborder[i1]
        if was1:
            self.vborder[i0] = 1
        if not was0 and was1:
            self._propagate_borders(i0, i1, deleted0, deleted1)
        start = len(self.refs_tid)
        removed = self._update_triangles(i0, i0, deleted0)
        removed += self._update_triangles(i0, i1, deleted1)
        count = len(self.refs_tid) - start
        if count <= self.tcount[i0]:
            s = self.tstart[i0]
            self.refs_tid[s:s + count] = self.refs_tid[start:]
            self.refs_tvertex[s:s + count] = self.refs_tvertex[start:]
        else:
            self.tstart[i0] = start
        self.tcount[i0] = count
        return removed

    def compact(self) -> Tuple[np.ndarray, np.ndarray]:
        faces = np.asarray([self.tv[i] for i in range(len(self.tv)) if not self.deleted[i]], dtype=np.int64).reshape(-1, 3)
        used = np.zeros(len(self.p), dtype=bool)
        used[faces.reshape(-1)] = True
        new_index = np.cumsum(used) - 1
        vertices = np.asarray(self.p, dtype=np.float64)[used]
        return vertices, new_index[faces]


def _simplify_python(vertices, faces, target_count, aggressiveness, max_iterations, update_rate, alpha, K, max_error,
                     custom_quadrics, target_ids, min_edge_length, edge_filter) -> Tuple[np.ndarray, np.ndarray]:
    s = _Simplifier(vertices, faces)
    groups = target_ids is not None
    if groups:
        s.tid = [int(x) for x in np.asarray(target_ids)]
    triangle_count, deleted_triangles, previous = len(s.tv), 0, 0
    for iteration in range(max_iterations):
        if triangle_count - deleted_triangles <= target_count:
            break
        if iteration % update_rate == 0:
            s.update_mesh(iteration, custom_quadrics)
        s.dirty = [0] * len(s.tv)
        threshold = min(alpha * (iteration + K) ** aggressiveness, max_error)
        err = np.asarray([e[3] for e in s.err])
        for i in np.nonzero(err <= threshold)[0].tolist():
            if s.deleted[i] or s.dirty[i] or s.err[i][3] > threshold:
                continue
            for j in range(3):
                if s.err[i][j] < threshold:
                    removed = s.try_collapse(i, j, groups, min_edge_length, edge_filter)
                    if removed >= 0:
                        deleted_triangles += removed
                        break
            if triangle_count - deleted_triangles <= target_count:
                break
        if triangle_count - deleted_triangles <= target_count:
            break
        if previous == deleted_triangles and threshold >= max_error:
            break
        previous = deleted_triangles
    return s.compact()


def _has_fork() -> bool:
    try:
        import pyfqmr_triflow  # noqa: F401
    except ImportError:
        return False
    return True


def simplify_constrained(vertices: np.ndarray, faces: np.ndarray, face_count: int, max_error: float,
                         custom_quadrics: Optional[np.ndarray] = None, target_ids: Optional[np.ndarray] = None,
                         min_edge_length: float = -1.0, aggressiveness: float = 7.0, max_iterations: int = 200,
                         backend: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simplify a triangle mesh by constrained quadric edge collapse, as TriFlow's fork of pyfqmr does.

    Args:
        vertices (`np.ndarray` of shape `(num_vertices, 3)`):
            The vertex positions.
        faces (`np.ndarray` of shape `(num_faces, 3)`):
            The triangles.
        face_count (`int`):
            Stop once the mesh has at most this many triangles.
        max_error (`float`):
            The largest area-normalised quadric error a collapse may have.
        custom_quadrics (`np.ndarray` of shape `(num_vertices, 10)`, *optional*):
            A quadric per vertex, `[m11, m12, m13, m14, m22, m23, m24, m33, m34, m44]` of a symmetric 4x4 matrix,
            added to the geometric quadrics when placing a collapsed vertex.
        target_ids (`np.ndarray` of shape `(num_vertices,)`, *optional*):
            The group of every vertex, named by its seed vertex, or -1 for none.
        min_edge_length (`float`, *optional*, defaults to -1.0):
            An edge between two groups collapses only when shorter than this.
        aggressiveness (`float`, *optional*, defaults to 7.0):
            How fast the error threshold grows with the iterations.
        max_iterations (`int`, *optional*, defaults to 200):
            The number of passes over the triangles.
        backend (`str`, *optional*):
            `"fork"` for TriFlow's compiled fork of pyfqmr, `"python"` for the port here. By default the fork when
            it is installed.

    Returns:
        `Tuple[np.ndarray, np.ndarray]`: The vertices (float64) and triangles of the simplified mesh.
    """
    backend = backend or ("fork" if _has_fork() else "python")
    if backend == "fork":
        import pyfqmr_triflow

        simplifier = pyfqmr_triflow.Simplify()
        simplifier.setMesh(np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32))
        simplifier.simplify_mesh(target_count=face_count, aggressiveness=aggressiveness, max_iterations=max_iterations,
                                 preserve_border=False, verbose=False, lossless=False, threshold_lossless=max_error,
                                 custom_quadratics=custom_quadrics, target_vertex_ids=target_ids, min_edge_length=min_edge_length)
        v, f, _ = simplifier.getMesh()
        return np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int64)
    if backend != "python":
        raise ValueError(f"unknown backend {backend!r}")
    return _simplify_python(vertices, faces, face_count, aggressiveness, max_iterations, 5, 1e-9, 3, max_error,
                            custom_quadrics, target_ids, min_edge_length, None)


def collapse_short_edges(vertices: np.ndarray, faces: np.ndarray, min_length: float, max_iterations: int = 200
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Collapse every edge shorter than `min_length` onto the one of its ends with the smaller quadric error, in passes
    over the triangles, under the border and pinch rules of [`simplify_constrained`].

    This stands in for the MeshLib decimation TriFlow runs on its input, which merges vertices closer than a voxel
    without moving them. It is not the same algorithm (MeshLib orders all collapses by error), so the results
    differ in detail.

    Returns:
        `Tuple[np.ndarray, np.ndarray]`: The vertices (float64) and triangles.
    """
    sq = min_length * min_length

    def short(p0, p1):
        return (p0[0] - p1[0]) ** 2 + (p0[1] - p1[1]) ** 2 + (p0[2] - p1[2]) ** 2 < sq

    s = _Simplifier(vertices, faces)
    for iteration in range(max_iterations):
        if iteration % 5 == 0:
            s.update_mesh(iteration, None)
        s.dirty = [0] * len(s.tv)
        collapsed = False
        for i in range(len(s.tv)):
            if s.deleted[i] or s.dirty[i]:
                continue
            for j in range(3):
                if s.try_collapse(i, j, False, -1.0, short, endpoints=True) >= 0:
                    collapsed = True
                    break
        if not collapsed:
            break
    return s.compact()
