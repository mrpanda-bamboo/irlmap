"""Streets that run through a house (user feedback: several tunnel portals stood inside each other in a station
building, the wall round them was torn and one looked into the house).

A "tunnel" that is a way through a house has no portal and no hill over it. The house gets one clean opening as wide
as the lane, cut exactly along its edges, and the opening is lined: walls, ceiling and floor from one face of the
house to the other. The same goes for a house corner reaching into any other lane: cut off along the lane's edge
and closed there.

mark(...)    which tunnels are such ways (Road.passage; tunnels.tunnels leaves them out)
build(...)   cuts the houses, returns the lining and the walkways"""

from __future__ import annotations

import numpy as np

from .. import native
from ..mesh import Mesh
from . import roads as R
from . import closed

WALK = 0.9           # m beside the lane inside a marked passage
EASE = 6.0           # m over which that room goes back to the plain lane outside
HEAD = 4.6           # m: ceiling above the road
LOW = 1.4            # m above the road: is the lane's edge inside a house there?
FINE = 0.25          # m between the samples along a street
COLS = 9             # sample lines across the lane
LAMP_EVERY = 8.0
_AROUND = np.array([(np.cos(a), np.sin(a), 0.0) for a in np.arange(12) * np.pi / 6 + 0.13])


def _under(p, z, polys):
    """Heights of the lowest roof triangle more than 3 m above (p, z), nan where none is."""
    T = closed.tris(polys)
    if not len(T):
        return np.full(len(p), np.nan)
    h = closed._over(T, p)
    h = np.where(h > z[:, None] + 3.0, h, np.inf)
    lo = h.min(axis=1)
    return np.where(np.isfinite(lo), lo, np.nan)


def mark(areas, roads, log=print) -> int:
    """Road.passage for tunnels under the roof of a house that stands at the street's own level."""
    count = 0
    for r in roads:
        r.passage = False
        if not r.tunnel or r.z is None or len(r.pts) < 2:
            continue
        lo, hi = r.pts.min(axis=0) - 2, r.pts.max(axis=0) + 2
        z = np.asarray(r.z, float)
        on = np.zeros(len(r.pts), bool)
        for a in areas:
            b = getattr(a, "b3d", None)
            if b is None or not b.walls or not b.roofs or not a.tags.get("building"):
                continue
            g = np.asarray(a.outers[0], float)
            if (g.max(axis=0) < lo).any() or (g.min(axis=0) > hi).any():
                continue
            if min(float(w[:, 2].min()) for w in b.walls) > float(np.median(z)) + 2.0:
                continue                     # (a house on the hill over a real tunnel)
            on |= np.isfinite(_under(r.pts, z, b.roofs))
        if on.mean() > 0.5:
            r.passage, count = True, count + 1
    if count:
        log(f"Tunnels: {count} of them are ways through a house")
    return count


def clear_ground(tiles, roads, gap=0.06) -> int:
    """The ground stays under the lane and its walkways in a passage."""
    n = 0
    for r in roads:
        if not getattr(r, "passage", False):
            continue
        reach = r.hw + WALK + 1.2 + (float(np.max(r.flare)) if r.flare is not None else 0.0)
        lo, hi = r.pts.min(axis=0) - reach, r.pts.max(axis=0) + reach
        for t in tiles:
            P = t.positions
            m = np.flatnonzero((P[:, :2] > lo).all(axis=1) & (P[:, :2] < hi).all(axis=1))
            if not len(m):
                continue
            tt, dist, _ = R._project_many(P[m, :2].astype(float), r.pts[:-1], r.pts[1:])
            k = dist.argmin(axis=1)
            i = np.arange(len(m))
            z = r.z[k] + np.clip(tt[i, k], 0, 1) * (r.z[k + 1] - r.z[k]) - gap - 0.03 * r.hw
            low = (dist[i, k] < reach) & (P[m, 2] > z)
            P[m[low], 2] = z[low]
            n += int(low.sum())
    return n


# -- the street as one line ----------------------------------------------------------------------
class Line:
    """Points of a street (its pieces joined end to end) every FINE m: p, z, left, half width of the opening."""

    def __init__(self, roads, chain):
        P, Z, W, E, D = [], [], [], [], []
        for ri, rev in chain:
            r = roads[ri]
            n = len(r.pts)
            fl = r.flare if r.flare is not None and len(r.flare) == n else np.zeros(n)
            shown = R.driven(r) if not r.tunnel else np.ones(n, bool)
            o = slice(None, None, -1) if rev else slice(None)
            P.append(r.pts[o]), Z.append(np.asarray(r.z, float)[o]), W.append((r.hw + fl)[o])
            E.append(np.full(n, WALK if getattr(r, "passage", False) else 0.0)), D.append(shown[o])
        P, Z, W, E, D = (np.concatenate(v) for v in (P, Z, W, E, D))
        keep = np.r_[True, np.hypot(*np.diff(P, axis=0).T) > 0.02]
        P, Z, W, E, D = P[keep], Z[keep], W[keep], E[keep], D[keep]
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        self.s = np.arange(0.0, s[-1] + 1e-6, FINE) if len(P) > 1 else np.zeros(1)
        self.p = np.column_stack([np.interp(self.s, s, P[:, k]) for k in (0, 1)])
        self.z = np.interp(self.s, s, Z)
        self.w = np.interp(self.s, s, W)
        e = np.interp(self.s, s, E)
        on = np.flatnonzero(e > WALK - 0.01)
        if len(on):
            far = np.abs(self.s[:, None] - self.s[on][None, :]).min(axis=1) if len(on) * len(self.s) < 4e7 else 1e9
            e = np.maximum(e, np.clip(1 - far / EASE, 0, 1) * WALK)
        self.walk = e
        self.on = np.interp(self.s, s, D.astype(float)) > 0.99
        d = np.gradient(self.p, axis=0) if len(self.p) > 1 else np.array([[1.0, 0.0]])
        d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        self.left = np.column_stack([-d[:, 1], d[:, 0]])

    def at(self, s, u, h=0.0):
        """Points at s along, u (-1 right .. 1 left) of the opening's half width across, h above the road."""
        s, u = np.broadcast_arrays(np.asarray(s, float), np.asarray(u, float))
        k = np.clip(s / FINE, 0, len(self.s) - 1.000001)
        i = k.astype(int)
        f = (k - i)[..., None]
        half = self.w + self.walk
        p = self.p + 0.0
        a = p[i] + self.left[i] * (u * half[i])[..., None]
        b = p[i + 1] + self.left[i + 1] * (u * half[i + 1])[..., None]
        z = self.z[i] * (1 - f[..., 0]) + self.z[i + 1] * f[..., 0]
        return np.concatenate([a * (1 - f) + b * f, (z + h)[..., None]], axis=-1)


def _triangles(chunks, details=False):
    out = []
    for m, off in chunks.values():
        for mat, part in m.parts.items():
            if mat.startswith("irl_d_") != details or not len(part.indices):
                continue
            P = np.asarray(part.positions, float) + [off[0], off[1], 0.0]
            out.append(P[np.asarray(part.indices, int).reshape(-1, 3)])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


class House:
    def __init__(self, T):
        self.o = np.array([*T[:, :, :2].mean(axis=(0, 1)), 0.0])       # (single precision in the caster)
        self.T = T - self.o
        n = np.cross(self.T[:, 1] - self.T[:, 0], self.T[:, 2] - self.T[:, 0])
        self.n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        self.bvh = native.Bvh(self.T)

    def inside(self, q):
        """Points q (n, 3) surrounded by the inner faces of walls, with something of the house overhead."""
        q = np.asarray(q, float).reshape(-1, 3) - self.o
        if not len(q):
            return np.zeros(0, bool)
        n, k = len(q), len(_AROUND)
        org, d = np.repeat(q, k, axis=0), np.tile(_AROUND, (n, 1))
        t, i, _ = self.bvh.cast(org, d, 80.0)
        back = (i >= 0) & ((self.n[np.maximum(i, 0)] * d).sum(axis=1) > 0.02)
        up = self.bvh.cast(q, (0, 0, 1), 150.0)[1] >= 0
        return (back.reshape(n, k).sum(axis=1) >= 0.6 * k) & up

    def touched(self, line, half):
        """Samples of a street where a wall of the house stands in the lane between LOW and HEAD."""
        n = len(line.s)
        hit = np.zeros(n, bool)
        for h in (0.6, LOW, 3.0, 4.2):
            a, b = line.at(line.s, -half, h) - self.o, line.at(line.s, half, h) - self.o
            hit |= self.bvh.cast(a, b - a, 1.0, any_hit=True)[1] >= 0
            for u in np.linspace(-half, half, COLS):
                q = line.at(line.s, u, h) - self.o
                m = self.bvh.cast(q[:-1], q[1:] - q[:-1], 1.0, any_hit=True)[1] >= 0
                hit[:-1] |= m
                hit[1:] |= m
        return hit & line.on


def _runs(m):
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _spans(house, line, i0, i1, u, h):
    """[(s0, s1)] along the sample line u where it runs inside the house at height h, the ends found exactly."""
    s = line.s[i0:i1]
    m = house.inside(line.at(s, u, h))
    for a, b in _runs(~m):                    # (single misses between walls inside the house)
        if a > 0 and b < len(m) and (b - a) * FINE < 1.5:
            m[a:b] = True
    out = []
    for a, b in _runs(m):
        if (b - a) * FINE < 0.4:
            continue
        ends = []
        for k_in, k_out in ((a, a - 1), (b - 1, b)):
            if not 0 <= k_out < len(s):
                ends.append(s[k_in])
                continue
            x, y = s[k_in], s[k_out]
            for _ in range(6):
                mid = (x + y) / 2
                if house.inside(line.at([mid], u, h))[0]:
                    x = mid
                else:
                    y = mid
            ends.append((x + y) / 2)
        out.append(tuple(ends))
    return out


# -- cutting -------------------------------------------------------------------------------------
def prism(line, i, j, half=1.0, low=-0.3, head=HEAD, grow=0.0):
    """Half spaces (n (k, 3), d (k,)), inside n.x < d, of the lane between samples i and j."""
    a, b = line.at([line.s[i], line.s[j]], -half), line.at([line.s[i], line.s[j]], half)
    if grow:
        for q0, q1, k in ((a, b, i), (b, a, i)):
            e = q0[:, :2] - q1[:, :2]
            q0[:, :2] += e / np.maximum(np.hypot(*e.T), 1e-9)[:, None] * grow
    ring = np.array([a[0], a[1], b[1], b[0]])           # (counter-clockwise from above: right, forward, left)
    N, D = [], []
    for k in range(4):
        p, q = ring[k, :2], ring[(k + 1) % 4, :2]
        e = q - p
        n = np.array([e[1], -e[0]]) / max(np.hypot(*e), 1e-9)
        N.append((n[0], n[1], 0.0)), D.append(n @ p)
    along = line.p[j] - line.p[i]
    L = max(float(along @ along), 1e-9)
    g = (line.z[j] - line.z[i]) / L * along
    for sg, h in ((1.0, head), (-1.0, low)):
        N.append((-g[0] * sg, -g[1] * sg, sg)), D.append(sg * (line.z[i] + h - g @ line.p[i]))
    return np.array(N), np.array(D)


def _clip(poly, n, d):
    """(inside, outside) of a convex polygon (k, 8: position, normal, uv) at the plane n.x = d."""
    v = poly[:, :3] @ n - d
    if (v <= 1e-6).all():
        return poly, None
    if (v >= -1e-6).all():
        return None, poly
    ins, out = [], []
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        if v[i] <= 0:
            ins.append(poly[i])
        if v[i] >= 0:
            out.append(poly[i])
        if v[i] * v[j] < 0:
            q = poly[i] + (poly[j] - poly[i]) * (v[i] / (v[i] - v[j]))
            ins.append(q), out.append(q)
    return (np.array(ins) if len(ins) > 2 else None), (np.array(out) if len(out) > 2 else None)


def cut(part, prisms, offset=(0.0, 0.0)) -> int:
    """Take the prisms out of a Part exactly along their faces. Returns the triangles that were cut."""
    if not len(part.indices) or not prisms:
        return 0
    off = np.array([offset[0], offset[1], 0.0])
    P = np.asarray(part.positions, float) + off
    I = np.asarray(part.indices, int).reshape(-1, 3)
    T = P[I]
    todo = {}
    for N, D in prisms:
        v = np.einsum("tvk,pk->tvp", T, N) - D
        for t in np.flatnonzero(~(v >= -1e-6).all(axis=1).any(axis=1)):
            todo.setdefault(int(t), []).append((N, D))
    if not todo:
        return 0
    V = np.column_stack([P, np.asarray(part.normals, float), np.asarray(part.uvs, float)])
    keep = np.ones(len(I), bool)
    new, n_cut = [], 0
    for t, ps in todo.items():
        polys = [V[I[t]]]
        changed = False
        for N, D in ps:
            rest = []
            for q in polys:
                inner, outer = q, []
                for n, d in zip(N, D):
                    inner, o = _clip(inner, n, d)
                    if o is not None:
                        outer.append(o)
                    if inner is None:
                        break
                if inner is None:
                    rest.append(q)
                else:
                    changed = True
                    rest += outer
            polys = rest
        if changed:
            keep[t] = False
            n_cut += 1
            new += polys
    if not n_cut:
        return 0
    pos, nrm, uvs = list(part.positions), list(part.normals), list(part.uvs)
    idx = [tuple(map(int, t)) for t in I[keep]]
    for q in new:
        base = len(pos)
        pos += [tuple(v) for v in (q[:, :3] - off).tolist()]
        nrm += [tuple(v) for v in q[:, 3:6].tolist()]
        uvs += [tuple(v) for v in q[:, 6:].tolist()]
        for k in range(1, len(q) - 1):
            if np.linalg.norm(np.cross(q[k, :3] - q[0, :3], q[k + 1, :3] - q[0, :3])) > 1e-7:
                idx.append((base, base + k, base + k + 1))
    part.positions, part.normals, part.uvs, part.indices = pos, nrm, uvs, idx
    return n_cut


DETAIL_REACH = 2.4       # m: a window with its shutters goes as a whole


def drop_details(mesh, prisms, offset=(0.0, 0.0)) -> int:
    """Windows, doors and balconies touched by an opening go whole (no half window beside it)."""
    off = np.array([offset[0], offset[1], 0.0])
    lo, hi, hit, where = [], [], [], []
    for mat, part in mesh.parts.items():
        if not mat.startswith("irl_d_") or not len(part.indices):
            continue
        T = (np.asarray(part.positions, float) + off)[np.asarray(part.indices, int).reshape(-1, 3)]
        h = np.zeros(len(T), bool)
        for N, D in prisms:
            v = np.einsum("tvk,pk->tvp", T, N) - D
            h |= ~(v >= -1e-6).all(axis=1).any(axis=1)
        lo.append(T.min(axis=1)), hi.append(T.max(axis=1)), hit.append(h)
        where += [(mat, k) for k in range(len(T))]
    if not hit or not np.concatenate(hit).any():
        return 0
    lo, hi, hit = np.concatenate(lo), np.concatenate(hi), np.concatenate(hit)
    metal = np.array([m == "irl_d_metal" for m, _ in where])
    first = np.flatnonzero(hit)
    c = (lo + hi) / 2
    near = np.zeros(len(hit), bool)
    for k in first:
        near |= (np.abs(c - c[k]) < DETAIL_REACH).all(axis=1)
    near &= ~metal
    front = [k for k in first if not metal[k]]
    while front:
        k = front.pop()
        more = np.flatnonzero(near & ~hit & (lo <= hi[k] + 0.07).all(axis=1) & (hi >= lo[k] - 0.07).all(axis=1))
        hit[more] = True
        front += more.tolist()
    gone = {}
    for k in np.flatnonzero(hit):
        gone.setdefault(where[k][0], set()).add(where[k][1])
    for mat, ks in gone.items():
        part = mesh.parts[mat]
        part.indices = [t for k, t in enumerate(part.indices) if k not in ks]
        if not part.indices:
            del mesh.parts[mat]
    return int(hit.sum())


# -- lining --------------------------------------------------------------------------------------
def _band(mesh, mat, A, B, want, w):
    """Quads between two lines of points (n, 3)."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff((A + B) / 2, axis=0), axis=1))]
    for i in range(len(A) - 1):
        if s[i + 1] - s[i] < 0.01:
            continue
        R._face(mesh, mat, [tuple(A[i]), tuple(A[i + 1]), tuple(B[i + 1]), tuple(B[i])], want(i) if callable(want) else want,
                [(s[i] / 2.5, 0), (s[i + 1] / 2.5, 0), (s[i + 1] / 2.5, w / 2.5), (s[i] / 2.5, w / 2.5)])


def _along(a, b):
    return np.linspace(a, b, max(2, int(np.ceil((b - a) / 1.0)) + 1))


def _line_opening(mesh, house, line, i0, i1):
    """Side walls and ceiling of the opening between the samples i0 and i1. Returns the ceiling's length."""
    length = 0.0
    for u in (-1.0, 1.0):
        for a, b in _spans(house, line, i0, i1, u * 1.01, LOW):
            s = _along(a, b)
            q = line.at(s, u * 1.02, LOW)
            t, hit, _ = house.bvh.cast(q - house.o, (0, 0, 1), 60.0)
            top = np.where(hit >= 0, np.minimum(LOW + t, HEAD), HEAD)
            lo, hi = line.at(s, u, -0.5), line.at(s, u, 0.0)
            hi[:, 2] += top
            _band(mesh, "irl_concrete", lo, hi, lambda i, u=u, s=s: np.r_[
                -line.left[min(int(s[i] / FINE), len(line.left) - 1)] * u, 0.0], HEAD)
    us = np.linspace(-1.0, 1.0, COLS)
    cols = [_spans(house, line, i0, i1, u, HEAD + 0.1) for u in us]
    for c, (u0, u1) in enumerate(zip(us[:-1], us[1:])):
        A, B = list(cols[c]), list(cols[c + 1])
        for a in A:
            m = [b for b in B if min(a[1], b[1]) - max(a[0], b[0]) > 0]
            for b in m:
                k = max(2, int(np.ceil(max(a[1] - a[0], b[1] - b[0]))) + 1)
                _band(mesh, "irl_concrete", line.at(np.linspace(*a, k), u0, HEAD), line.at(np.linspace(*b, k), u1, HEAD),
                      (0, 0, -1), 0.8)
                length = max(length, a[1] - a[0])
            if not m:
                _corner(mesh, house, line, a, u0, u1)
        for b in B:
            if not any(min(a[1], b[1]) - max(a[0], b[0]) > 0 for a in A):
                _corner(mesh, house, line, b, u1, u0)
    return length


def _corner(mesh, house, line, a, u0, u1):
    """The ceiling under a house corner that ends between two sample lines."""
    s = _along(*a)
    x, y = np.full(len(s), float(u0)), np.full(len(s), float(u1))
    for _ in range(6):
        mid = (x + y) / 2
        m = house.inside(line.at(s, mid, HEAD + 0.1))
        x, y = np.where(m, mid, x), np.where(m, y, mid)
    x[[0, -1]] = u0
    _band(mesh, "irl_concrete", line.at(s, u0, HEAD), line.at(s, x, HEAD), (0, 0, -1), 0.5)


def _walkways(mesh, line, roads_z):
    """Floor between the lane and the walls where the opening is wider than the lane."""
    for a, b in _runs((line.walk > 0.02) & line.on):
        if b - a < 2:
            continue
        i = np.arange(a, b, 4)
        i = np.r_[i, b - 1] if i[-1] != b - 1 else i
        for sg in (-1.0, 1.0):
            pi = line.p[i] + line.left[i] * (sg * (line.w[i] - 0.3))[:, None]
            po = line.p[i] + line.left[i] * (sg * (line.w[i] + line.walk[i] + 0.02))[:, None]
            zi, zo = roads_z(line, i, sg * (line.w[i] - 0.3)) - 0.03, roads_z(line, i, sg * line.w[i]) - 0.01
            _band(mesh, "sw_walk", np.column_stack([pi, zi]), np.column_stack([po, zo]), (0, 0, 1), WALK + 0.3)


def _lamps(mesh, line, i0, i1):
    for s in np.arange(line.s[i0] + 3.0, line.s[i1 - 1] - 2.0, LAMP_EVERY):
        a, b = line.at([s - 0.6, s + 0.6], -0.05, HEAD - 0.03), line.at([s - 0.6, s + 0.6], 0.05, HEAD - 0.03)
        R._face(mesh, "irl_tunnel_lamp", [tuple(a[0]), tuple(a[1]), tuple(b[1]), tuple(b[0])], (0, 0, -1),
                [(0, 0), (1, 0), (1, 1), (0, 1)])


def build(chunks, roads, log=print):
    """Openings through the houses for every street that runs through or into one. chunks: {key: (Mesh, offset)},
    cut in place. -> (lining Mesh, walkways Mesh)"""
    lining, floor = Mesh(), Mesh()
    T = _triangles(chunks)
    if not len(T) or native.lib is None:
        return lining, floor
    house = House(T)
    done, prisms, wide, n_open, metres = set(), [], [], 0, 0.0

    def surface(line, i, o):
        z = line.z[i].copy()
        for ri in line.ids:
            r = roads[ri]
            if len(r.pts) < 2:
                continue
            q = line.p[i] + line.left[i] * np.asarray(o)[:, None]
            tt, dist, _ = R._project_many(line.p[i], r.pts[:-1], r.pts[1:])
            on = dist.min(axis=1) < 0.05
            if on.any():
                z[on] = R._surface_at_pts(r, q[on])
        return z
    for ri, r in enumerate(roads):
        if ri in done or r.z is None or len(r.pts) < 2 or (r.tunnel and not getattr(r, "passage", False)):
            continue
        chain = [(k, rev) for k, rev in (r.chain or [(ri, False)])
                 if roads[k].z is not None and len(roads[k].pts) > 1]
        # (real tunnels and bridges in the street end the line: they have walls of their own)
        parts, cur = [], []
        for k, rev in chain:
            o = roads[k]
            if o.tunnel and not getattr(o, "passage", False):
                parts.append(cur)
                cur = []
            else:
                cur.append((k, rev))
        parts.append(cur)
        done |= {k for k, _ in chain}
        for part in parts:
            if not part:
                continue
            line = Line(roads, part)
            line.ids = [k for k, _ in part]
            if len(line.s) < 3:
                continue
            _walkways(floor, line, surface)
            hit = house.touched(line, 0.97)
            if not hit.any():
                continue
            pad = int(round(1.0 / FINE))
            for a, b in _runs(np.convolve(hit, np.ones(12 * pad + 1), "same") > 0):
                a, b = max(a, 0), min(b, len(line.s))
                if b - a < 3:
                    continue
                k = np.flatnonzero(hit[a:b]) + a
                i0, i1 = max(k[0] - 2 * pad, 0), min(k[-1] + 2 * pad + 1, len(line.s))
                L = _line_opening(lining, house, line, i0, i1)
                if L > 6:
                    _lamps(lining, line, i0, i1)
                n_open += 1
                metres += L
                step = np.r_[np.arange(i0, i1 - 1, pad), i1 - 1]
                for i, j in zip(step[:-1], step[1:]):
                    prisms.append(prism(line, i, j))
                    wide.append(prism(line, i, j, grow=0.15, head=HEAD + 0.15))
    n = gone = 0
    if prisms:
        boxes = []
        for (N, D) in prisms:
            c = [np.linalg.solve(np.array([N[a], N[b], N[z]]), np.array([D[a], D[b], D[z]]))
                 for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)) for z in (4, 5)]
            boxes.append((np.min(c, axis=0), np.max(c, axis=0)))
        for mesh, off in chunks.values():
            P = [np.asarray(p.positions, float) for p in mesh.parts.values() if len(p.positions)]
            if not P:
                continue
            lo = np.min([p.min(axis=0) for p in P], axis=0) + [off[0], off[1], 0]
            hi = np.max([p.max(axis=0) for p in P], axis=0) + [off[0], off[1], 0]
            near = [k for k, (a, b) in enumerate(boxes) if (a < hi).all() and (b > lo).all()]
            if not near:
                continue
            gone += drop_details(mesh, [wide[k] for k in near], off)
            for mat, part in list(mesh.parts.items()):
                if not mat.startswith("irl_d_"):
                    n += cut(part, [prisms[k] for k in near], off)
                    if not part.indices:
                        del mesh.parts[mat]
        log(f"Buildings: {n_open} openings for streets through or into a house, {metres:.0f} m lined "
            f"({n} triangles cut, {gone} of windows and doors beside them)")
    return lining, floor
