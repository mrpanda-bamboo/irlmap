"""Last pass over the finished surface: knocks out of the lines that are driven.

Every height rule before works on road profiles; what a wheel feels is the sum of them (mouths, pins, camber,
paving). Here the finished triangles are measured along the traffic lanes and the ideal line, as tools/track_sim.py
does, and where a car would be thrown by more than LIMIT the line's height is eased. The difference becomes a smooth
field of height changes that every mesh follows (road, kerb, paving, ground, paint), so no joint opens."""

from __future__ import annotations

import numpy as np

from .. import native

DS = 0.25
LIMIT = 0.42            # g; track_sim counts from 0.6
FAST, TOP = 1.3, 27.8   # the ideal line is measured at this share of the traffic's speed, at most TOP m/s
MOVE = 0.30             # m: most the surface moves
FULL, FADE = 2.2, 6.5   # m beside the line: whole change / none
LEVEL = 1.5             # m above or below the line: another level
SIGMAS = (1.0, 2.0, 4.0, 7.0, 11.0)     # m
PASSES = 6              # (lines that part or cross pull at each other: Hardbruecke needed four)


def _gauss(z, sigma):
    r = int(np.ceil(3 * sigma / DS))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) * DS / sigma) ** 2)
    # (mirrored through the end point: the slope at the ends stays)
    a, b = 2 * z[0] - z[1:r + 1][::-1], 2 * z[-1] - z[-r - 1:-1][::-1]
    return np.convolve(np.r_[a, z, b], k / k.sum(), "valid")


def _throw(z, v):
    """Vertical acceleration (g) of a car on the profile z (every DS m) at v m/s."""
    m = np.convolve(np.pad(z, 2, mode="edge"), np.ones(5) / 5, "valid")
    h = 4
    acc = np.zeros(len(m))
    acc[h:-h] = (m[2 * h:] - 2 * m[h:-h] + m[:-2 * h]) / (h * DS) ** 2 * v[h:-h] ** 2 / 9.81
    return acc


def ease(z, v, limit=LIMIT):
    """The profile with every place that throws a car eased, by the shortest smoothing that is enough."""
    out = z.copy()
    for sigma in SIGMAS:
        r = int(np.ceil(3 * sigma / DS))
        if len(z) < 2 * r + 4:
            break
        bad = np.abs(_throw(out, v)) > limit
        if not bad.any():
            break
        k = max(2, int(2.0 * sigma / DS))
        near = np.convolve(bad.astype(float), np.ones(2 * k + 1), "same") > 0
        w = np.convolve(near.astype(float), np.hanning(2 * k + 3)[1:-1] / np.hanning(2 * k + 3).sum(), "same")
        w[:4] = w[-4:] = 0.0
        out = out + np.clip(w, 0, 1) * (_gauss(out, sigma) - out)
    return z + np.clip(out - z, -MOVE, MOVE)


def _resample(p, v):
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    at = np.arange(0.0, s[-1], DS)
    return np.column_stack([np.interp(at, s, p[:, k]) for k in range(3)]), np.interp(at, s, v)


class Field:
    """Height changes given along lines, for any vertex."""
    CELL = 16.0

    def __init__(self):
        self.runs = []          # (points (n, 3), change (n,))
        self.cells = {}

    def add(self, p, dz):
        on = np.flatnonzero(np.abs(dz) > 0.002)
        if not len(on):
            return
        for g in np.split(on, np.flatnonzero(np.diff(on) > 8) + 1):
            for a in range(g[0], g[-1] + 1, 160):           # (short pieces; they share their joint point)
                i = slice(max(a - 1, 0), min(a + 161, g[-1] + 2, len(p)))
                k = len(self.runs)
                self.runs.append((p[i], dz[i]))
                lo = np.floor((p[i][:, :2].min(axis=0) - FADE) / self.CELL).astype(int)
                hi = np.floor((p[i][:, :2].max(axis=0) + FADE) / self.CELL).astype(int)
                for x in range(lo[0], hi[0] + 1):
                    for y in range(lo[1], hi[1] + 1):
                        self.cells.setdefault((x, y), []).append(k)

    def at(self, P):
        P = np.asarray(P, float)
        out = np.zeros(len(P))
        if not self.runs or not len(P):
            return out
        key = np.floor(P[:, :2] / self.CELL).astype(int)
        code = key[:, 0] * 100003 + key[:, 1]
        have = {x * 100003 + y: ks for (x, y), ks in self.cells.items()}
        sel = np.flatnonzero(np.isin(code, np.fromiter(have, np.int64)))
        order = sel[np.argsort(code[sel], kind="stable")]
        for grp in np.split(order, np.flatnonzero(np.diff(code[order])) + 1):
            if not len(grp):
                continue
            num, den = np.zeros(len(grp)), np.zeros(len(grp))
            for k in have[code[grp[0]]]:
                q, dz = self.runs[k]
                for a in range(0, len(grp), 4000):
                    g = P[grp[a:a + 4000]]
                    d = np.hypot(g[:, None, 0] - q[None, :, 0], g[:, None, 1] - q[None, :, 1])
                    i = d.argmin(axis=1)
                    t = np.clip((FADE - d[np.arange(len(g)), i]) / (FADE - FULL), 0.0, 1.0)
                    w = t * t * (3 - 2 * t) * (np.abs(g[:, 2] - q[i, 2]) < LEVEL)
                    num[a:a + 4000] += w * dz[i]
                    den[a:a + 4000] += w
            out[grp] = num / np.maximum(den, 1.0)
        return out


class Smooth:
    def __init__(self):
        self.fields = []

    def apply(self, P):
        """The vertices (n, 3) moved."""
        P = np.array(P, float).reshape(-1, 3)
        for f in self.fields:
            P[:, 2] += f.at(P)
        return P

    def mesh(self, mesh):
        for part in mesh.parts.values():
            if len(part.positions):
                part.positions = [tuple(q) for q in self.apply(part.positions).tolist()]


def plan(tris, lines, log=print) -> Smooth:
    """tris: finished drivable triangles; lines: [(points (n, 3), speed m/s)]."""
    S = Smooth()
    if native.lib is None or not len(tris) or not lines:
        return S
    tris = np.asarray(tris, float)
    lines = [_resample(np.asarray(p, float), np.asarray(v, float)) for p, v in lines]
    before = left = 0
    for k in range(PASSES + 1):
        o = np.r_[tris[:, 0, :2].mean(axis=0), 0.0]
        b = native.Bvh(tris - o)
        F, n = Field(), 0
        for p, v in lines:
            if len(p) < 60:
                continue
            d = np.gradient(p[:, :2], axis=0)
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            L = np.column_stack([-d[:, 1], d[:, 0]])
            Z, miss = [], np.zeros(len(p), bool)
            for side in (-0.76, 0.0, 0.76):
                q = np.column_stack([p[:, :2] + L * side, p[:, 2] + 1.0]) - o
                t, i, _ = b.cast(q, (0, 0, -1), 3.0)
                miss |= i < 0
                Z.append(np.where(i >= 0, q[:, 2] - t, np.nan))
            z = np.mean(Z, axis=0)
            if miss.mean() > 0.98:
                continue
            at = np.arange(len(p))                          # (no surface there: nothing to ease)
            z = np.interp(at, at[~miss], z[~miss])
            off = np.convolve(miss.astype(float), np.ones(9), "same") > 0
            n += int(((np.abs(_throw(z, v)) > 0.6) & ~off).sum())
            F.add(np.column_stack([p[:, :2], z]), np.where(off, 0.0, ease(z, v) - z))
        before, left = (n, n) if k == 0 else (before, n)
        if k == PASSES or not F.runs or (k >= 2 and n == 0):
            break
        S.fields.append(F)
        tris = tris.copy()
        flat = tris.reshape(-1, 3)
        flat[:, 2] += F.at(flat)
    log(f"Roads: {before} points that throw a car on the driven lines, {left} left after easing the surface")
    return S


def lines_of(ai, lanes):
    """[(points local, speed)] of the finished traffic lanes and ideal line, speeds as track_sim takes them."""
    out = []
    for _, _, ln in lanes or ():
        p = np.array(ln["p"], float).reshape(-1, 3)
        out.append((np.column_stack([p[:, 0], -p[:, 2], p[:, 1]]), np.resize(np.array(ln["v"], float), len(p)) / 3.6))
    if ai:
        n = int(np.frombuffer(ai, "<i4", 2)[1])
        p = np.frombuffer(ai, "<f4", n * 5, 16).reshape(n, 5)[:, :3].astype(float)
        v = np.clip(np.frombuffer(ai, "<f4", n * 18, 16 + n * 20 + 4).reshape(n, 18)[:, 0].astype(float), 1.4, TOP)
        q = np.column_stack([p[:, 0], -p[:, 2], p[:, 1]])
        if out:
            A, V = np.concatenate([a for a, _ in out]), np.concatenate([b for _, b in out])
            for a in range(0, n, 500):
                d = np.hypot(q[a:a + 500, None, 0] - A[None, :, 0], q[a:a + 500, None, 1] - A[None, :, 1])
                v[a:a + 500] = np.minimum(v[a:a + 500], FAST * np.where(d < 40.0, V, 0.0).max(axis=1).clip(8.0))
        out.append((q, v))
    return out


def move_lines(S, ai, lanes):
    """Ideal line and lanes on the eased surface: (ai bytes, lanes)."""
    def line(b):
        n = int(np.frombuffer(b, "<i4", 2)[1])
        a = np.frombuffer(b, "<f4", n * 5, 16).reshape(n, 5).copy()
        a[:, 1] = S.apply(np.column_stack([a[:, 0], -a[:, 2], a[:, 1]]))[:, 2]
        raw = np.frombuffer(b, "<i4", n * 5, 16).reshape(n, 5)[:, 4]
        a.view("<i4")[:, 4] = raw                       # (the id is an integer)
        return b[:16] + a.tobytes() + b[16 + n * 20:]
    out = []
    for name, b, ln in lanes or ():
        p = np.array(ln["p"], float).reshape(-1, 3)
        p[:, 1] = S.apply(np.column_stack([p[:, 0], -p[:, 2], p[:, 1]]))[:, 2]
        out.append((name, line(b), {**ln, "p": [round(float(c), 2) for c in p.ravel()]}))
    return line(ai) if ai else ai, out


# -- nothing low over a driven line ----------------------------------------------------------------
KEEP_SIDE, KEEP_HIGH = 1.35, 4.1        # m beside / above a driven line that stay free of details and leaves


def beside_lines(lines, P, reach=KEEP_SIDE):
    """(distance, height of the line) of each vertex to the nearest driven line within reach (else inf, nan);
    of several levels the highest line that is not above the vertex counts."""
    P = np.asarray(P, float).reshape(-1, 3)
    dist, zl = np.full(len(P), np.inf), np.full(len(P), np.nan)
    if not len(P) or not lines:
        return dist, zl
    cell = 4.0
    code = lambda c: c[:, 0] * 100003 + c[:, 1]
    S = np.concatenate([_resample(np.asarray(p, float), np.asarray(v, float))[0][::2] for p, v in lines])
    sc = code(np.floor(S[:, :2] / cell).astype(int))
    o = np.argsort(sc, kind="stable")
    S, sc = S[o], sc[o]
    pc = np.floor(P[:, :2] / cell).astype(int)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            k = code(pc + [dx, dy])
            a, b = np.searchsorted(sc, k, "left"), np.searchsorted(sc, k, "right")
            sel = np.flatnonzero(b > a)
            for j in range(int((b - a)[sel].max()) if len(sel) else 0):
                q = sel[a[sel] + j < b[sel]]
                s = S[a[q] + j]
                d = np.hypot(P[q, 0] - s[:, 0], P[q, 1] - s[:, 1])
                ok = (d < reach) & (s[:, 2] < P[q, 2] + 0.5) & (P[q, 2] - s[:, 2] < 12.0)
                better = ok & (d < dist[q])
                dist[q[better]], zl[q[better]] = d[better], s[better, 2]
    return dist, zl


def clear_details(mesh, lines, offset=(0.0, 0.0), prefix="irl_d_") -> int:
    """House details (balconies, canopies, shutters) hanging over a driven line are taken off."""
    cut = 0
    for mat, part in list(mesh.parts.items()):
        if not mat.startswith(prefix) or not len(part.indices):
            continue
        P = np.asarray(part.positions, float) + [offset[0], offset[1], 0.0]
        tri = np.asarray(part.indices, int).reshape(-1, 3)
        # (the middle of the triangle and of its sides as well: a slab's corners can stand clear on both sides)
        Q = np.concatenate([P[tri].reshape(-1, 3), 0.5 * (P[tri] + P[tri[:, [1, 2, 0]]]).reshape(-1, 3)])
        d, z = beside_lines(lines, Q)
        bad = (np.isfinite(d) & (Q[:, 2] < z + KEEP_HIGH)).reshape(2, -1, 3).any(axis=(0, 2))
        if bad.any():
            cut += int(bad.sum())
            part.indices = [tuple(t) for t in tri[~bad].tolist()]
            if not part.indices:
                del mesh.parts[mat]
    return cut


def lift_leaves(P, lines):
    """Leaves hanging low over a driven line (squares, junction corners: outside every carriageway's own rule)."""
    P = np.array(P, float)
    d, z = beside_lines(lines, P, reach=2.0)
    low = np.isfinite(d) & (P[:, 2] < z + 4.6)
    P[low, 2] = z[low] + 4.6
    return P


def clear_ground(P, tri, lines, sink=0.12):
    """Ground standing in a driven line (a chip of bank at the nose of a level wall, a track bed's shoulder) goes
    under the road: vertices of triangles reaching above the line within a car's width. -> (P, triangles changed)."""
    P, tri = np.array(P, float), np.asarray(tri, int).reshape(-1, 3)
    if not len(tri) or not lines:
        return P, 0
    d, _ = beside_lines(lines, P, reach=5.0)
    cand = np.flatnonzero(np.isfinite(d)[tri].any(axis=1))
    if not len(cand):
        return P, 0
    T = P[tri[cand]]
    W = np.array([[a, b, 1 - a - b] for a in np.linspace(0, 1, 5) for b in np.linspace(0, 1 - a, 5)])
    Q = np.einsum("wk,nkc->nwc", W, T).reshape(-1, 3)
    dq, zq = beside_lines(lines, Q, reach=1.1)
    bad = np.isfinite(dq) & (Q[:, 2] > zq - 0.03) & (Q[:, 2] < zq + 1.4)
    bad = bad.reshape(len(cand), -1)
    hit = bad.any(axis=1)
    low = np.where(bad, zq.reshape(bad.shape), np.inf).min(axis=1) - sink
    for t, z in zip(tri[cand[hit]], low[hit]):
        P[t, 2] = np.minimum(P[t, 2], z)
    return P, int(hit.sum())


def lift_eaves(mesh, lines, offset=(0.0, 0.0)) -> int:
    """Eaves reaching over a driven line end KEEP_HIGH above it (they are lifted, a hole in the roof would show)."""
    n = 0
    for mat, part in mesh.parts.items():
        if not mat.startswith("irl_roof") or not len(part.positions):
            continue
        P = np.asarray(part.positions, float)
        d, z = beside_lines(lines, P + [offset[0], offset[1], 0.0], reach=2.0)
        low = np.isfinite(d) & (P[:, 2] > z + 2.9) & (P[:, 2] < z + KEEP_HIGH)
        if low.any():
            P[low, 2] = z[low] + KEEP_HIGH
            part.positions = [tuple(q) for q in P.tolist()]
            n += int(low.sum())
    return n
