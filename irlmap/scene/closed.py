"""Surveyed houses are closed on every side (user feedback: one looked through roofs from above and between wall
and roof into the house).

The survey delivers triangles whose corners often do not meet: a roof half next to the other one, a wall ending
below its eave. Nothing of a house may be left out only because its corners do not match:

roofs(...)   which roof pieces belong to the house: a loose one is only left out where it hangs over another roof
gaps(...)    wall pieces from the top of a wall up to the roof over it
lids(...)    flat pieces over parts of the ground plan no roof covers"""

from __future__ import annotations

import numpy as np

from ..mesh import triangulate

CELL = 0.25          # m: raster of the ground plan
FLOATS = 0.3         # m: a loose piece this far above the roof below it hangs in the air
COVERED = 0.8        # ... when this share of it lies over that roof
GAP_MIN, GAP_MAX = 0.02, 4.0     # m between a wall's top and the roof over it that are closed
COLUMN = 0.25        # m: width of the columns a wall is looked at in
PLANE = 0.06         # m: wall pieces this close to one plane belong together
LAP = 0.03           # m a closing piece reaches down over the wall
HOLE_MIN = 0.5       # m2: ground plan without a roof that gets a lid


def tris(polys):
    out = [p[[a, b, c]] for p in polys for a, b, c in triangulate(p[:, :2])]
    return np.array(out) if out else np.zeros((0, 3, 3))


def area(p) -> float:
    """Area of a planar polygon (k, 3)."""
    q = p - p[0]
    return float(np.linalg.norm(np.cross(q[1:-1], q[2:]).sum(axis=0))) / 2


class Plan:
    """Heights over the ground plan of one house on a raster."""

    def __init__(self, pts):
        lo, hi = pts[:, :2].min(axis=0) - 2 * CELL, pts[:, :2].max(axis=0) + 2 * CELL
        self.o = lo
        self.n = tuple(((hi - lo) / CELL).astype(int) + 1)

    def top(self, T):
        """Highest of the triangles per cell, -inf where there is none."""
        out = np.full(self.n, -np.inf)
        for t in T:
            q = (t[:, :2] - self.o) / CELL - 0.5
            lo = np.maximum(np.floor(q.min(axis=0)).astype(int), 0)
            hi = np.minimum(np.ceil(q.max(axis=0)).astype(int) + 1, self.n)
            if (hi <= lo).any():
                continue
            a, b, c = q
            d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(d) < 1e-6:
                continue
            X, Y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij")
            u = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / d
            v = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / d
            m = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
            z = t[0, 2] + u * (t[1, 2] - t[0, 2]) + v * (t[2, 2] - t[0, 2])
            s = out[lo[0]:hi[0], lo[1]:hi[1]]
            s[m] = np.maximum(s[m], z[m])
        return out


def roofs(pieces, joined):
    """pieces with joined[i] False (no corner in common with the rest of the house) stay unless they hang over
    a roof that is there anyway."""
    if all(joined) or not pieces:
        return list(pieces)
    plan = Plan(np.concatenate(pieces))
    base = plan.top(tris([p for p, j in zip(pieces, joined) if j]))
    out = []
    for p, j in zip(pieces, joined):
        if not j:
            t = plan.top(tris([p]))
            m = np.isfinite(t)
            on = m & np.isfinite(base)
            if m.any() and on.sum() >= COVERED * m.sum() and np.median(t[on] - base[on]) > FLOATS:
                continue
        out.append(p)
    return out


def _over(T, p):
    """Heights of triangles T (m, 3, 3) over the points p (n, 2): (n, m), nan where a triangle is not over it."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    ok = np.abs(d) > 1e-6
    d = np.where(ok, d, 1.0)
    X, Y = p[:, None, 0] - a[None, :, 0], p[:, None, 1] - a[None, :, 1]
    u = (X * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * Y) / d
    v = ((b[:, 0] - a[:, 0]) * Y - X * (b[:, 1] - a[:, 1])) / d
    z = a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2])
    eps = 1e-3
    return np.where(ok & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps), z, np.nan)


def _planes(walls):
    """Vertical wall polygons grouped by the plane they lie in: [(outward normal, a point of it, [polygons])]."""
    out = []
    for w in walls:
        q = np.roll(w, -1, axis=0)
        n = np.array([np.sum((w[:, 1] - q[:, 1]) * (w[:, 2] + q[:, 2])),
                      np.sum((w[:, 2] - q[:, 2]) * (w[:, 0] + q[:, 0]))])
        ln = np.hypot(*n)
        if ln < 1e-6:
            continue
        n = n / ln
        for g in out:
            if g[0] @ n > 0.9998 and np.abs((w[:, :2] - g[1]) @ g[0]).max() < PLANE:
                g[2].append(w)
                break
        else:
            out.append((n, w[0, :2].copy(), [w]))
    return out


def _columns(polys, h, o, s):
    """Where the wall is at the places s along it: (bottoms, tops), one row per polygon, inf where it is not."""
    lo, hi = np.full((len(polys), len(s)), np.inf), np.full((len(polys), len(s)), -np.inf)
    for k, w in enumerate(polys):
        u = (w[:, :2] - o) @ h
        v, zq = np.roll(u, -1), np.roll(w[:, 2], -1)
        d = np.where(np.abs(v - u) < 1e-9, np.nan, v - u)
        with np.errstate(invalid="ignore"):
            t = (s[:, None] - u) / d
            z = np.where((t >= 0) & (t <= 1), w[:, 2] + t * (zq - w[:, 2]), np.nan)
        on = np.isfinite(z)
        some = on.any(axis=1)
        lo[k] = np.where(some, np.where(on, z, np.inf).min(axis=1), np.inf)
        hi[k] = np.where(some, np.where(on, z, -np.inf).max(axis=1), -np.inf)
    return lo, hi


def feet(walls):
    """Keys (5 cm in plan) of the wall corners with no wall under them. The survey cuts walls into triangles with
    corners of their own along a gable: the only point there is the top one, and sunk into the ground
    with the real feet it opened a gap of up to a metre under the roof."""
    low, high = {}, set()
    for n, o, polys in _planes(walls):
        h = np.array([-n[1], n[0]])
        P = np.concatenate(polys)
        u = (P[:, :2] - o) @ h
        eps = min(0.01, float(np.ptp(u)) / 4)
        lo = np.minimum(_columns(polys, h, o, u - eps)[0].min(axis=0), _columns(polys, h, o, u + eps)[0].min(axis=0))
        for p, under in zip(P, lo):
            k = (round(p[0] * 20), round(p[1] * 20))
            low[k] = min(low.get(k, np.inf), p[2])
            if under < p[2] - 0.3:
                high.add((*k, round(p[2] * 20)))
    return {k: z for k, z in low.items() if (*k, round(z * 20)) not in high}


def gaps(walls, roof_polys):
    """[(quad (4, 3), normal)] closing what is open in the walls: between a wall's top and the roof over it and
    between its pieces. Column by column along every wall plane, whatever triangles the survey cut it into."""
    T = tris(roof_polys)
    if not len(T) or not walls:
        return []
    out = []
    for n, o, polys in _planes(walls):
        h = np.array([-n[1], n[0]])
        u = np.concatenate([(w[:, :2] - o) @ h for w in polys])
        a, b = float(u.min()), float(u.max())
        if b - a < 0.05:
            continue
        k = max(1, int(np.ceil((b - a) / COLUMN)))
        e = np.linspace(a, b, k + 1)
        s = np.concatenate([e[:-1] + 1e-3, e[1:] - 1e-3])                 # both sides of every column
        lo, hi = _columns(polys, h, o, s)
        there = np.isfinite(lo).any(axis=0)
        order = np.argsort(lo, axis=0)
        lo, hi = np.take_along_axis(lo, order, axis=0), np.take_along_axis(hi, order, axis=0)
        reach = np.maximum.accumulate(hi, axis=0)
        p = o + s[:, None] * h
        roof = np.full(len(s), np.inf)
        for inn in (0.02, 0.12, 0.35):                 # (a roof that begins a little behind the wall's face)
            z = _over(T, p - n * inn)
            z = np.where(z > reach[-1][:, None] - 0.05, z, np.inf)
            roof = np.where(np.isfinite(roof), roof, np.nanmin(np.where(np.isnan(z), np.inf, z), axis=1))
        spans = [(reach[-1], roof)] + [(reach[j], lo[j + 1]) for j in range(len(lo) - 1)]
        for z0, z1 in spans:
            ok = there & np.isfinite(z0) & np.isfinite(z1)
            z0, z1 = np.where(ok, z0, 0.0), np.where(ok, z1, 0.0)
            gap = z1 - z0
            col = ok[:k] & ok[k:] & (np.maximum(gap[:k], gap[k:]) > GAP_MIN) & (np.maximum(gap[:k], gap[k:]) <= GAP_MAX)
            j = 0
            while j < k:
                if not col[j]:
                    j += 1
                    continue
                m = j + 1                               # (columns in one line are one quad)
                while m < k and col[m] and _straight(e, z0, z1, k, j, m):
                    m += 1
                q0, q1 = o + e[j] * h, o + e[m] * h
                zl, zr = min(z0[j], z1[j]) - LAP, min(z0[k + m - 1], z1[k + m - 1]) - LAP
                out.append((np.array([(*q0, zl), (*q1, zr), (*q1, max(z1[k + m - 1], zr + LAP)), (*q0, max(z1[j], zl + LAP))]), n))
                j = m
    return out


def _straight(e, z0, z1, k, j, m):
    """Do the columns j..m have straight lower and upper lines?"""
    x = np.r_[e[j:m + 1], e[j + 1:m + 2]]
    f = (x - e[j]) / (e[m + 1] - e[j])
    for z in (z0, z1):
        v = np.r_[z[j:m + 1], z[k + j:k + m + 1]]
        if np.abs(v - (v[0] + f * (v[-1] - v[0]))).max() > 0.012:
            return False
    return True


def lids(grounds, roof_polys, walls):
    """[quad (4, 3)] over the ground plan where no roof is: rows of raster cells at the height of the roof beside."""
    if not grounds or not roof_polys:
        return []
    plan = Plan(np.concatenate(list(grounds) + list(roof_polys)))
    g = np.isfinite(plan.top(tris(grounds)))
    r = plan.top(tris(roof_polys))
    open_ = g & ~np.isfinite(r)
    for k in (-1, 1):                 # (the rim of the raster is no hole)
        for ax in (0, 1):
            open_ &= np.roll(g, k, axis=ax)
    if open_.sum() * CELL * CELL < HOLE_MIN:
        return []
    out = []
    for i, j0, j1 in _rows(open_):
        lo, hi = max(j0 - 4, 0), j1 + 4
        near = r[max(i - 4, 0):i + 5, lo:hi]
        near = near[np.isfinite(near)]
        z = float(np.median(near)) if len(near) else float(r[np.isfinite(r)].min())
        x0, y0 = plan.o + np.array([i, j0]) * CELL
        x1, y1 = plan.o + np.array([i + 1, j1]) * CELL
        out.append(np.array([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]))
    return out


def _rows(m):
    for i in np.flatnonzero(m.any(axis=1)):
        d = np.diff(np.concatenate([[0], m[i].astype(int), [0]]))
        yield from ((i, a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))
