"""Engine-neutral triangle meshes (Z up, metres) and polygon helpers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Part:
    """Triangles that share one material."""
    positions: list = field(default_factory=list)
    normals: list = field(default_factory=list)
    uvs: list = field(default_factory=list)
    indices: list = field(default_factory=list)

    @property
    def vertex_count(self):
        return len(self.positions)


class Mesh:
    def __init__(self):
        self.parts: dict[str, Part] = {}

    def part(self, material: str) -> Part:
        return self.parts.setdefault(material, Part())

    def add_tri(self, material, p, n, uv):
        """p, uv: three vertices each; n: one face normal or three vertex normals."""
        part = self.part(material)
        base = len(part.positions)
        p = [tuple(map(float, v)) for v in p]
        uv = [tuple(map(float, v)) for v in uv]
        if len(n) == 3 and not np.isscalar(n[0]):
            ns = [tuple(map(float, v)) for v in n]
        else:
            ns = [tuple(map(float, n))] * 3
        # Winding follows the normal, so callers never have to think about it.
        geo = np.cross(np.subtract(p[1], p[0]), np.subtract(p[2], p[0]))
        if np.dot(geo, np.sum(ns, axis=0)) < 0:
            p[1], p[2] = p[2], p[1]
            ns[1], ns[2] = ns[2], ns[1]
            uv[1], uv[2] = uv[2], uv[1]
        part.positions += p
        part.normals += ns
        part.uvs += uv
        part.indices.append((base, base + 1, base + 2))

    def add_quad(self, material, p, n, uv):
        """Quad p0..p3 counter-clockwise when seen from the front."""
        self.add_tri(material, (p[0], p[1], p[2]), n, (uv[0], uv[1], uv[2]))
        self.add_tri(material, (p[0], p[2], p[3]), n, (uv[0], uv[2], uv[3]))

    def extend(self, other: "Mesh", offset=(0.0, 0.0, 0.0)):
        ox, oy, oz = offset
        for mat, src in other.parts.items():
            dst = self.part(mat)
            base = len(dst.positions)
            dst.positions += [(x + ox, y + oy, z + oz) for x, y, z in src.positions]
            dst.normals += src.normals
            dst.uvs += src.uvs
            dst.indices += [(a + base, b + base, c + base) for a, b, c in src.indices]

    @property
    def vertex_count(self):
        return sum(p.vertex_count for p in self.parts.values())

    def is_empty(self):
        return not any(p.indices for p in self.parts.values())


def face_normal(a, b, c):
    n = np.cross(np.subtract(b, a), np.subtract(c, a))
    length = np.linalg.norm(n)
    return n / length if length > 1e-12 else np.array([0.0, 0.0, 1.0])


def signed_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def clean_ring(ring: np.ndarray, min_len: float = 0.05) -> np.ndarray:
    """Drop duplicate/near-duplicate vertices and make the ring counter-clockwise."""
    out = [ring[0]]
    for p in ring[1:]:
        if np.linalg.norm(p - out[-1]) > min_len:
            out.append(p)
    if len(out) > 1 and np.linalg.norm(out[0] - out[-1]) <= min_len:
        out.pop()
    r = np.array(out)
    if len(r) >= 3 and signed_area(r) < 0:
        r = r[::-1]
    return r


def triangulate(ring: np.ndarray) -> list[tuple[int, int, int]]:
    """Ear clipping for a simple counter-clockwise polygon. Falls back to a fan."""
    n = len(ring)
    if n < 3:
        return []
    idx = list(range(n))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def inside(p, a, b, c):
        return cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0

    guard = 0
    while len(idx) > 3 and guard < 10 * n:
        guard += 1
        m = len(idx)
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = ring[i0], ring[i1], ring[i2]
            if cross(a, b, c) <= 1e-9:
                continue  # reflex or degenerate
            if any(inside(ring[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:
            break  # no ear found (self-intersecting input)
    if len(idx) == 3:
        tris.append(tuple(idx))
    elif len(idx) > 3:
        tris += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]
    return tris


def min_area_rect(points: np.ndarray):
    """Minimum-area bounding rectangle: (centre, (along, across) axes, (half_len, half_wid))."""
    pts = np.asarray(points, dtype=np.float64)
    hull = convex_hull(pts)
    best = None
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        ln = np.linalg.norm(e)
        if ln < 1e-9:
            continue
        u = e / ln
        v = np.array([-u[1], u[0]])
        pu, pv = hull @ u, hull @ v
        area = (pu.max() - pu.min()) * (pv.max() - pv.min())
        if best is None or area < best[0]:
            c = u * (pu.max() + pu.min()) / 2 + v * (pv.max() + pv.min()) / 2
            best = (area, c, u, v, (pu.max() - pu.min()) / 2, (pv.max() - pv.min()) / 2)
    _, c, u, v, hu, hv = best
    if hv > hu:  # make u the long axis
        u, v, hu, hv = v, -u, hv, hu
    return c, (u, v), (hu, hv)


def convex_hull(pts: np.ndarray) -> np.ndarray:
    p = sorted(map(tuple, pts))
    if len(p) <= 2:
        return np.array(p)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(p):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1])
