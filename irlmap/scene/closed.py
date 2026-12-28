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


FOOT_MIN = 0.03      # m between the lower end of a wall and the ground: an opening one can look into
FOOT_MAX = 6.5       # m: a wall ending higher up belongs to something else
FOOT_STEP = 1.2      # m of wall looked at in one piece
FOOT_IN = 0.3        # m the new wall reaches into the ground


def feet_down(chunks, ground, road_at, log=print) -> int:
    """House walls that end above the finished ground are carried down to it. The survey leaves walls out, and squares
    and streets lie lower than its ground: one looked into the hollow house at the foot of the wall (user feedback).
    chunks: {key: (mesh, offset)}; ground: finished surfaces (n, 3, 3); road_at(points (n, 3)) -> bool: over a
    carriageway, where the opening is the way through."""
    from .. import native
    if native.lib is None or not len(ground):
        return 0
    base = np.r_[ground[0, 0, :2], 0.0]
    whole, parts = [np.asarray(ground, float)], []
    for mesh, off in chunks.values():
        for mat, part in mesh.parts.items():
            if not len(part.indices) or not mat.startswith(("irl_wall", "irl_roof", "irl_plinth")):
                continue
            I = np.asarray(part.indices, int).reshape(-1, 3)
            T = (np.asarray(part.positions, float) + [*off, 0.0])[I]
            whole.append(T)
            if mat.startswith("irl_wall"):
                parts.append((mesh, mat, part, off, I, T))
    allt = np.concatenate(whole)
    bvh = native.Bvh((allt - base).astype(np.float32), np.ones(len(allt), np.uint8))
    done, metres = 0, 0.0
    for mesh, mat, part, off, I, T in parts:
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        K = np.round(T * 20).astype(np.int64) @ np.array([73856093, 19349663, 83492791])
        nxt, last = [1, 2, 0], [2, 0, 1]
        k0, k1 = K.ravel(), K[:, nxt].ravel()
        _, inv, cnt = np.unique(np.column_stack([np.minimum(k0, k1), np.maximum(k0, k1)]), axis=0, return_inverse=True,
                                return_counts=True)
        A, B, C = T.reshape(-1, 3), T[:, nxt].reshape(-1, 3), T[:, last].reshape(-1, 3)
        N = np.repeat(n, 3, axis=0)
        ln = np.linalg.norm((B - A)[:, :2], axis=1)
        e = np.flatnonzero((cnt[inv.ravel()] == 1) & (np.abs(N[:, 2]) < 0.3) & (ln > 0.1)
                           & (np.abs(B[:, 2] - A[:, 2]) < 0.6 * ln) & (C[:, 2] > np.maximum(A[:, 2], B[:, 2]) - 0.01))
        if not len(e):
            continue
        uv = np.asarray(part.uvs, float)[I].reshape(-1, 2)
        m = np.maximum(np.ceil(ln[e] / FOOT_STEP).astype(int), 1)
        r = np.repeat(np.arange(len(e)), m)
        i = np.arange(len(r)) - np.repeat(np.r_[0, np.cumsum(m)[:-1]], m)
        ee = e[r]
        D = B[ee] - A[ee]
        P, Q = A[ee] + D * (i / m[r])[:, None], A[ee] + D * ((i + 1) / m[r])[:, None]
        h = N[ee] * [1, 1, 0]
        h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-9)
        drop = np.zeros((len(r), 3))
        for j, f in enumerate((0.06, 0.5, 0.94)):
            q = P + (Q - P) * f
            t, hit, _ = bvh.cast(q + h * 0.06 + [0, 0, 0.02] - base, (0, 0, -1), FOOT_MAX + 1)
            g = np.where(hit >= 0, t - 0.02, 0.0)
            drop[:, j] = np.where(g <= FOOT_MAX, np.maximum(g, 0.0), 0.0)
            shut = drop[:, j] < FOOT_MIN
            for k in (0.15, 0.5, 0.85):                # (another wall already there, a hand behind or in front)
                t, hit, _ = bvh.cast(q + h * 0.25 - np.column_stack([np.zeros((len(q), 2)), drop[:, j] * k]) - base, -h, 0.6)
                shut |= hit >= 0
            # (an arcade or a storey standing out: the opening has a ceiling right behind the wall, nothing to look into)
            up, hit, _ = bvh.cast(q - h * 0.4 - [0, 0, 0.15] - base, (0, 0, 1), 1.0)
            shut |= (hit >= 0) & (drop[:, j] > 1.0)
            drop[shut, j] = 0.0
        deep = drop.max(axis=1)
        # the edge of a roof is no wall: a low band high over the ground (platform roofs, porches) stays as it is
        deep[deep > np.maximum(C[ee, 2] - np.minimum(A[ee, 2], B[ee, 2]), 0.4)] = 0.0
        k = np.flatnonzero(deep > FOOT_MIN)
        if not len(k):
            continue
        mid = (P[k] + Q[k]) / 2 - np.column_stack([np.zeros((len(k), 2)), deep[k]])
        k = k[~np.asarray(road_at(mid), bool)]
        for a in k.tolist():
            x = ee[a]
            u0, u1, u2 = uv[x], uv[x - x % 3 + (x % 3 + 1) % 3], uv[x - x % 3 + (x % 3 + 2) % 3]
            M = np.array([B[x] - A[x], C[x] - A[x], N[x]])
            if abs(np.linalg.det(M)) < 1e-6:
                continue
            G = np.linalg.solve(M, np.array([u1 - u0, u2 - u0, [0.0, 0.0]]))      # (the wall's own texture goes on)
            low = deep[a] + FOOT_IN
            quad = np.array([P[a], Q[a], Q[a] - [0, 0, low], P[a] - [0, 0, low]])
            t = [tuple(v) for v in (u0 + (quad - A[x]) @ G).tolist()]
            q = [tuple(v) for v in (quad - [*off, 0.0]).tolist()]
            for tri in ((0, 1, 2), (0, 2, 3)):
                p = [q[c] for c in tri]
                if np.dot(np.cross(np.subtract(p[1], p[0]), np.subtract(p[2], p[0])), h[a]) < 0:
                    tri = tri[::-1]
                mesh.add_tri(mat, [q[c] for c in tri], tuple(h[a]), [t[c] for c in tri])
            done += 1
            metres += float(np.linalg.norm((Q[a] - P[a])[:2]))
    if done:
        log(f"Buildings: {metres:.0f} m of house walls ended above the ground and were carried down to it")
    return done


STAND_MIN, STAND_MAX = 0.6, 14.0     # m between the foot of a small building and the water under it
STAND_AREA = 250.0                   # m2: a larger one is a house whose base the survey models
PIER_REACH = 8.0       # a bridge this near: the building stands on the head of its pier


def _hull(p):
    """Convex hull of the points (n, 2), counter-clockwise."""
    p = np.unique(np.round(p, 3), axis=0)
    if len(p) < 3:
        return p
    out = []
    for q in (p, p[::-1]):
        h = []
        for v in q:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (v[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (v[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(v)
        out += h[:-1]
    return np.array(out)


def _pieces(K):
    """Connected pieces of triangles; K (n, 3): vertex numbers. -> piece number per triangle."""
    lab = np.arange(K.max() + 1)
    while True:
        m = lab[K].min(axis=1)
        new = lab.copy()
        for j in range(3):
            np.minimum.at(new, K[:, j], m)
        new = new[new]
        if (new == lab).all():
            return lab[K[:, 0]]
        lab = new


def stand_in_water(chunks, ground, water, log=print, bridge=None) -> int:
    """A chapel on the pier of a bridge, a fishing hut on the bank: the survey models them from their floor up, and
    they hung in the air over the river (user feedback). They get a stone base down into the river bed.
    A small one beside a bridge stands on the head of its pier. chunks as in feet_down; ground / water / bridge: triangles."""
    from .. import native
    if native.lib is None or not len(water):
        return 0
    base = np.r_[water[0, 0, :2], 0.0]
    whole, flags, parts = [water, np.asarray(ground, float)], [np.full(len(water), 2), np.full(len(ground), 1)], []
    lo, hi = water[..., :2].min(axis=(0, 1)) - 20, water[..., :2].max(axis=(0, 1)) + 20
    for mesh, off in chunks.values():
        for mat, part in mesh.parts.items():
            if len(part.indices) and mat.startswith(("irl_wall", "irl_plinth", "irl_roof")):
                T = (np.asarray(part.positions, float) + [*off, 0.0])[np.asarray(part.indices, int).reshape(-1, 3)]
                c = T[:, 0, :2]
                T = T[((c > lo) & (c < hi)).all(axis=1)]
                whole.append(T)
                flags.append(np.full(len(T), 1))
                if len(T) and not mat.startswith("irl_roof"):
                    parts.append((mesh, off, T))
    if bridge is not None and len(bridge):
        whole.append(np.asarray(bridge, float))
        flags.append(np.full(len(bridge), 4))
    bvh = native.Bvh((np.concatenate(whole) - base).astype(np.float32), np.concatenate(flags).astype(np.uint8))
    done, seen = 0, []
    for mesh, off, T in parts:
        _, K = np.unique(np.round(T.reshape(-1, 3) * 20).astype(np.int64), axis=0, return_inverse=True)
        lab = _pieces(K.reshape(-1, 3))
        for u in np.unique(lab):
            V = T[lab == u].reshape(-1, 3)
            z0 = V[:, 2].min()
            foot = _hull(V[V[:, 2] < z0 + 0.4, :2])
            if len(foot) < 3 or np.ptp(V[:, 2]) < 1.0:
                continue
            mid = foot.mean(axis=0)
            size = np.ptp(foot, axis=0).prod()
            if not 1.0 < size < STAND_AREA or any(np.hypot(*(mid - m)) < 1.0 for m in seen):
                continue
            q = np.concatenate([foot + (mid - foot) * 0.06, mid[None]])
            q = np.column_stack([q, np.full(len(q), z0 - 0.05)]) - base
            t, i, _ = bvh.cast(q, (0, 0, -1), STAND_MAX, want=3)
            gap = np.where(i >= 0, t, np.inf)
            wet = (i >= 0) & (i < len(water))
            if not wet.any() or gap.min() < STAND_MIN or not np.isfinite(gap).all():
                continue
            low = z0 - gap.max() - 1.5
            # a bridge right beside it: the base is the head of its pier and joins it
            a = np.arange(48) * np.pi / 24
            rays = np.column_stack([np.cos(a), np.sin(a), np.zeros(48)])
            t, i, _ = bvh.cast(np.repeat([[*mid, z0 - 0.8] - base], 48, axis=0), rays, np.sqrt(size) / 2 + PIER_REACH, want=4)
            if (i >= 0).any() and size < 60.0:
                k = int(np.where(i >= 0, t, np.inf).argmin())
                reach = foot @ rays[k, :2]
                push = max(float(t[k] - (reach.max() - mid @ rays[k, :2])) + 0.4, 0.0)
                foot = _hull(np.concatenate([foot, foot + rays[k, :2] * push]))
            part = mesh.part("irl_plinth")
            s = 0.0
            for a, b in zip(foot, np.roll(foot, -1, axis=0)):
                L = float(np.hypot(*(b - a)))
                if L < 0.02:
                    continue
                n = (float((b - a)[1] / L), float(-(b - a)[0] / L), 0.0)
                k = len(part.positions)
                a_, b_ = a - off, b - off
                part.positions = list(part.positions) + [(*a_, low), (*b_, low), (*b_, z0 + 0.05), (*a_, z0 + 0.05)]
                part.normals = list(part.normals) + [n] * 4
                part.uvs = list(part.uvs) + [(s / 3, low / 3), ((s + L) / 3, low / 3), ((s + L) / 3, z0 / 3), (s / 3, z0 / 3)]
                part.indices = [tuple(int(v) for v in x) for x in np.asarray(part.indices, int).reshape(-1, 3)] \
                    + [(k, k + 1, k + 2), (k, k + 2, k + 3)]
                s += L
            k = len(part.positions)                      # its top, around the building
            part.positions = list(part.positions) + [(*(p - off), z0 + 0.05) for p in foot]
            part.normals = list(part.normals) + [(0.0, 0.0, 1.0)] * len(foot)
            part.uvs = list(part.uvs) + [(float(p[0]) / 3, float(p[1]) / 3) for p in foot]
            part.indices = list(part.indices) + [(k, k + j, k + j + 1) for j in range(1, len(foot) - 1)]
            seen.append(mid)
            done += 1
    if done:
        log(f"Buildings: {done} standing over water got a base down to the river bed "
            f"(first at {np.round(seen[0], 1).tolist()})")
    return done
