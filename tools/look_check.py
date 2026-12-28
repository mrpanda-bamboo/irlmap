"""Things a driver sees and laughs at, found without the game: rails that climb like stairs, end in the open or have
walls and masts on them, poles in a carriageway, wires through a bridge, loose blocks of parapet.

    py tools/look_check.py <track | sec:name> [...]

Every kind lists its places (x y, how many triangles or points); score() turns them into 0..100 like track_sim."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from trackray import DRIVE, ROAD, SEEN, WALL, Track  # noqa: E402

STEEP = 0.14           # slope of a rail nobody would believe (trams climb 0.08)
TWIST = 0.5            # cross tilt of a rail strip that looks torn
COST = {"rail steep": 1.0, "rail ends": 0.4, "on rails": 1.0, "mast on rails": 1.0, "pole in lane": 1.5, "wire through": 0.7,
        "loose block": 0.7, "paint stands up": 5.0, "paint in the air": 5.0, "lane step": 5.0}


def group(p, gap=8.0):
    """Points -> [(centre, count)], linked when closer than gap."""
    p = np.asarray(p, float).reshape(-1, np.shape(p)[-1] if len(p) else 3)
    out, todo = [], np.ones(len(p), bool)
    for i in range(len(p)):
        if not todo[i]:
            continue
        todo[i] = False
        heap, mine = [i], [i]
        while heap:
            k = heap.pop()
            m = np.flatnonzero(todo & (np.hypot(p[:, 0] - p[k, 0], p[:, 1] - p[k, 1]) < gap))
            todo[m] = False
            heap += m.tolist()
            mine += m.tolist()
        out.append((np.median(p[mine], axis=0), len(mine)))
    return sorted(out, key=lambda g: -g[1])


def parts(tri_v):
    """Connected pieces of a triangle list ((n, 3) ids of welded vertices): piece number per triangle."""
    n = int(tri_v.max()) + 1 if len(tri_v) else 0
    lab = np.arange(n)
    while True:
        m = lab[tri_v].min(axis=1)
        new = lab.copy()
        for c in range(3):
            np.minimum.at(new, tri_v[:, c], m)
        new = new[new]
        if (new == lab).all():
            return lab[tri_v[:, 0]]
        lab = new


def paint_faults(T: Track) -> dict:
    """Painted lines that climb from one level to another or hang in the air (the measure of the build, scene/paint.py)."""
    from irlmap.scene import paint
    of = np.array([T.mats[m[2]][0].name for m in T.mesh])
    k = np.flatnonzero(np.char.startswith(of, paint.PAINT[0])[T.of] | np.char.startswith(of, paint.PAINT[1])[T.of])
    if not len(k):
        return {}
    V = T.pos[T.idx[k]].astype(float)
    steep, _ = paint.faults(V)
    c = V.mean(axis=1)
    z, _ = T.down(c, above=0.05, reach=60.0, want=DRIVE | WALL)
    hang = ~(c[:, 2] - z < paint.HANG)
    return {"paint stands up": c[steep], "paint in the air": c[hang & ~steep]}


EDGE, STEEP = 0.09, 0.5


def lane_steps(T: Track, cell=0.4, low=0.22, high=1.4) -> np.ndarray:
    """Steps between two carriageways side by side without a wall between them (a street had half a metre between
    its lanes, user feedback). Heights on a grid seen from above. An evenly sloping surface is no step: hill tracks
    climb up to 40 %; it has to jump EDGE within 10 cm or be steeper than any road (STEEP over the 0.8 m)."""
    car = np.array([n[:6] == "1ROAD_" and (n[6:7].isdigit() or n[6:7] == "m" and n[7:8] in "-0123456789") for n in
                    (m[0] for m in T.mesh)])
    q = T.pos[T.idx[car[T.of]]]
    if not len(q):
        return np.zeros((0, 3))
    lo, hi = q[..., :2].min(axis=(0, 1)), q[..., :2].max(axis=(0, 1))
    out = []
    xs = np.arange(lo[0], hi[0], cell)
    for y0 in np.arange(lo[1], hi[1], 200.0):
        X, Y = np.meshgrid(xs, np.arange(y0, y0 + 201.0, cell))
        t, i, _ = T.cast(np.c_[X.ravel(), Y.ravel(), np.full(X.size, 3000.0)], (0, 0, -1), 3000.0, ROAD)
        z = np.where(i >= 0, 3000.0 - t, np.nan).reshape(X.shape)
        k = ((i >= 0) & car[T.of[np.maximum(i, 0)]]).reshape(X.shape)
        for ax in (0, 1):
            dz = np.roll(z, -2, ax) - z
            before = np.nan_to_num(np.abs(np.roll(z, 1, ax) - np.roll(z, 2, ax))) * 2
            g = np.argwhere(k & np.roll(k, -2, ax) & (np.abs(dz) - before > low) & (np.abs(dz) < high))
            g = g[(g[:, ax] < X.shape[ax] - 3) & (g[:, ax] > 2)]
            r, s = g.T
            far = (r + 2, s) if ax == 0 else (r, s + 2)
            a = np.c_[X[r, s], Y[r, s], np.maximum(z[r, s], z[far]) + 0.06]
            b = np.c_[X[far], Y[far], a[:, 2]]
            if len(a):
                a, b = a - (b - a) * 0.6, b + (b - a) * 0.6    # (not from inside the wall)
                shut = np.zeros(len(a), bool)            # a wall or a railing on it stands between the two
                for h in (0.0, 0.25, 0.55, 0.85):
                    _, w, _ = T.cast(a + [0, 0, h], b - a, 1.0, WALL | SEEN)
                    shut |= (w >= 0) & ((T.flag[np.maximum(w, 0)] & ROAD) == 0)
                p, q = np.c_[X[r, s], Y[r, s]], np.c_[X[far], Y[far]]
                f = np.linspace(0.0, 1.0, 2 * round(cell / 0.1) + 1)[None, :, None]
                line = (p[:, None] + (q - p)[:, None] * f).reshape(-1, 2)
                d, _, _ = T.cast(np.c_[line, np.full(len(line), 3000.0)], (0, 0, -1), 3000.0, ROAD)
                jump = np.abs(np.diff(d.reshape(len(p), -1), axis=1)).max(axis=1)
                flat = (jump < EDGE) & (np.abs(z[r, s] - z[far]) < STEEP * 2 * cell)
                out.append((a + (b - a) * 0.5)[~shut & ~flat])
    h = np.concatenate(out) if out else np.zeros((0, 3))
    return np.array([p for p, n in group(h, 3.0) if n > 3]).reshape(-1, 3)


def check(T: Track) -> dict:
    names = np.array([m[0] for m in T.mesh])
    of = names[T.of]
    has = lambda *k: np.logical_or.reduce([np.char.startswith(names, x) for x in k])[T.of]
    V = T.pos[T.idx].astype(float)
    nn = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    ln = np.maximum(np.linalg.norm(nn, axis=1), 1e-12)
    nz = np.abs(nn[:, 2]) / ln
    lo, hi = T.pos[:, :2][np.unique(T.idx[has("1GROUND_t")])].min(axis=0), T.pos[:, :2][np.unique(T.idx[has("1GROUND_t")])].max(axis=0)
    inside = lambda p, d=12.0: ((p[:, :2] > lo + d) & (p[:, :2] < hi - d)).all(axis=1)
    # (a map along a road has a ragged border: ground must go on ahead of a rail that ends)
    cells = np.unique(np.floor(V[has("1GROUND_t")].mean(axis=1)[:, :2] / 32.0).astype(int), axis=0)
    cells = {tuple(q) for q in cells.tolist()}
    goes_on = lambda p, d: np.array([tuple(q) in cells for q in np.floor((p[:, :2] + d[:, :2] * 16.0) / 32.0).astype(int).tolist()], bool)
    out = {**paint_faults(T), "lane step": lane_steps(T)}
    tram, head = has("rltram"), has("rlhead") & (nz > 0.5)
    rail = tram | head
    # the climb along the rail (longest edge); a strip 7 cm wide on cambered asphalt is no climb, only a real twist counts
    tilt = np.sqrt(np.maximum(1 - nz ** 2, 0)) / np.maximum(nz, 1e-6)
    ed = np.roll(V, -1, axis=1) - V
    run = np.linalg.norm(ed[:, :, :2], axis=2)
    far = np.argmax(run, axis=1)
    r = np.arange(len(V))
    slope = np.where(tilt > TWIST, tilt, np.abs(ed[r, far, 2]) / np.maximum(run[r, far], 1e-6))
    c = V.mean(axis=1)
    out["rail steep"] = c[(tram | has("rlhead")) & (slope > STEEP) & (tram | (nz > 0.5))]
    # rail points every ~1.5 m: ends, and what stands on them
    k = np.flatnonzero(rail)
    pts = np.concatenate([V[k].mean(axis=1), (V[k, 0] + V[k, 1]) / 2, (V[k, 1] + V[k, 2]) / 2, (V[k, 2] + V[k, 0]) / 2]) if len(k) else np.zeros((0, 3))
    if len(pts):
        _, i = np.unique(np.round(pts[:, :2] / 0.8).astype(int), axis=0, return_index=True)
        pts = pts[i]
        pts = pts[inside(pts)]
        t, hit, _ = T.cast(pts + [0, 0, 0.12], (0, 0, 1), 2.6, WALL)
        bad = hit >= 0
        nm = np.where(bad, of[np.maximum(hit, 0)], "")
        wagon = np.char.startswith(nm, "1WALL_rw") | np.char.startswith(nm, "rw")
        mast = np.char.find(nm, "mast") >= 0
        edge = np.char.startswith(nm, "1WALL_bwslab_irl_concrete")      # (the blocks that close a road at the map's edge)
        out["on rails"] = pts[bad & ~wagon & ~mast & ~edge]
        # masts beside the axis
        m = has("1WALL_catmast")
        if m.any():
            foot = V[m].reshape(-1, 3)
            z, _ = T.down(foot, above=0.6, reach=1.4)
            foot = foot[np.isfinite(z)]
            _, i = np.unique(np.round(foot[:, :2] / 0.5).astype(int), axis=0, return_index=True)
            foot = foot[i]
            cells = {}
            for j, q in enumerate(np.floor(pts[:, :2] / 2).astype(int)):
                cells.setdefault(tuple(q), []).append(j)
            on, lane = [], []
            for f in foot:
                q = np.floor(f[:2] / 2).astype(int)
                js = [j for a in (-1, 0, 1) for b in (-1, 0, 1) for j in cells.get((q[0] + a, q[1] + b), ())]
                if js and (np.hypot(*(pts[js, :2] - f[:2]).T) + 9 * (np.abs(pts[js, 2] - f[2]) > 1.5)).min() < 0.55:
                    on.append(f)
            z, i = T.down(foot, above=0.6, reach=1.6, want=ROAD)
            nm = np.where(i >= 0, of[np.maximum(i, 0)], "")
            road = np.array([n.startswith("1ROAD_") and n[6:7].isdigit() or n.startswith("1ROAD_m") for n in nm], bool)
            out["mast on rails"] = np.array(on).reshape(-1, 3)
            out["pole in lane"] = foot[road]
        # ends: nothing of a rail goes on within 1.6 m on one side
        # (one at a buffer stop, at a wall or under the roof of a hall is no fault)
        P, D = _ends(V[tram | has("rlhead")], inside)
        if len(P):
            ok = goes_on(P, D)
            P, D = P[ok], D[ok]
        if len(P):
            _, a, _ = T.cast(P - D * 1.6 + [0, 0, 0.95], D, 6.0, WALL)
            _, u, _ = T.cast(P + [0, 0, 0.6], (0, 0, 1), 25.0, WALL)
            roof = (u >= 0) & np.char.startswith(of[np.maximum(u, 0)], "1WALL_b") \
                & ~np.char.startswith(of[np.maximum(u, 0)], "1WALL_br") & ~np.char.startswith(of[np.maximum(u, 0)], "1WALL_bw")
            P = P[(a < 0) & ~roof]
        out["rail ends"] = P
    w = has("catwire", "1WALL_catwire")
    if w.any():
        a, b = V[w].min(axis=1), V[w].max(axis=1)
        j = np.argmax(np.linalg.norm(V[w] - np.roll(V[w], -1, axis=1), axis=2), axis=1)
        r = np.arange(int(w.sum()))
        a, b = V[w][r, j], V[w][r, (j + 1) % 3]
        L = np.linalg.norm(b - a, axis=1)
        ok = L > 0.6
        a, b, L = a[ok], b[ok], L[ok]
        d = (b - a) / L[:, None]
        t, hit, _ = T.cast(a + d * 0.25, d, (L - 0.5).max(initial=0.0), WALL | ROAD)
        bad = (hit >= 0) & (t < L - 0.5)
        nm = np.where(bad, of[np.maximum(hit, 0)], "")
        bad &= (np.char.find(nm, "mast") < 0)
        out["wire through"] = (a + d * t[:, None])[bad]
    # small loose pieces of parapet / walls standing on something drivable
    m = np.flatnonzero(has("1WALL_bwslab", "1WALL_bridge", "1WALL_deck"))
    if len(m):
        _, inv = np.unique(np.round(V[m].reshape(-1, 3) / 0.03).astype(np.int64), axis=0, return_inverse=True)
        lab = parts(inv.reshape(-1, 3))
        order = np.argsort(lab, kind="stable")
        cut = np.flatnonzero(np.diff(lab[order])) + 1
        small = []
        for g in np.split(m[order], cut):
            q = V[g].reshape(-1, 3)
            sz = np.ptp(q, axis=0)
            if np.hypot(sz[0], sz[1]) < 3.0 and 0.3 < sz[2] < 2.5:
                small.append((q.mean(axis=0), g))
        # (a corner piece of a longer wall is not loose: another piece begins within 0.3 m of it)
        lab_of = np.full(len(V), -1)
        lab_of[m] = lab
        W = V[m].reshape(-1, 3)
        wl = np.repeat(lab, 3)
        cells = {}
        want = {c for _, g in small for c in _around(V[g].reshape(-1, 3))}
        key = np.floor(W / 0.5).astype(int)
        for j, c in enumerate(map(tuple, key.tolist())):
            if c in want:
                cells.setdefault(c, []).append(j)
        loose = []
        for c0, g in small:
            q = np.unique(np.round(V[g].reshape(-1, 3), 2), axis=0)
            js = [j for c in _around(q) for j in cells.get(c, ()) if wl[j] != lab_of[g[0]]]
            if not js or np.linalg.norm(W[js][:, None] - q[None], axis=2).min() > 0.3:
                loose.append(c0)
        small = loose
        out["loose block"] = np.array(small).reshape(-1, 3)
    return out


def _around(q):
    k = {tuple(v) for v in np.floor(q / 0.5).astype(int).tolist()}
    return {(a + i, b + j, c + h) for a, b, c in k for i in (-1, 0, 1) for j in (-1, 0, 1) for h in (-1, 0, 1)}


def _ends(V, inside):
    """Places where a rail stops with nothing of another one within 1.6 m ahead."""
    e = np.concatenate([V[:, [0, 1]], V[:, [1, 2]], V[:, [2, 0]]])
    L = np.linalg.norm(e[:, 1] - e[:, 0], axis=1)
    lv = np.abs(e[:, 1, 2] - e[:, 0, 2]) < 0.6 * L + 0.02
    e = e[lv & (L > 0.3)]
    if not len(e):
        return np.zeros((0, 3)), np.zeros((0, 3))
    P = np.concatenate([e[:, 0], e[:, 1]])
    D = np.concatenate([e[:, 0] - e[:, 1], e[:, 1] - e[:, 0]])
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    _, i = np.unique(np.round(np.c_[P[:, :2] / 0.12, np.arctan2(D[:, 1], D[:, 0])]).astype(int), axis=0, return_index=True)
    P, D = P[i], D[i]
    # a point of any rail edge 0.15 .. 1.6 m ahead, within 0.35 m sideways?
    S = [e[:, 0] + (e[:, 1] - e[:, 0]) * f for f in np.linspace(0, 1, 4)]
    ln = np.linalg.norm(e[:, 1] - e[:, 0], axis=1)
    for q in np.flatnonzero(ln > 1.5):
        S.append(e[q, 0] + (e[q, 1] - e[q, 0]) * np.arange(0, 1, 0.7 / ln[q])[:, None])
    S = np.concatenate(S)
    _, i = np.unique(np.round(S / 0.1).astype(int), axis=0, return_index=True)
    S = S[i]
    cells = {}
    for j, q in enumerate(np.floor(S[:, :2] / 2).astype(int)):
        cells.setdefault(tuple(q), []).append(j)
    cells = {k_: np.array(v) for k_, v in cells.items()}
    bad = np.zeros(len(P), bool)
    for n in range(len(P)):
        q = np.floor(P[n, :2] / 2).astype(int)
        js = [cells[c] for a in (-1, 0, 1) for b in (-1, 0, 1) if (c := (q[0] + a, q[1] + b)) in cells]
        rel = S[np.concatenate(js)] - P[n]
        al = rel[:, 0] * D[n, 0] + rel[:, 1] * D[n, 1]
        la = np.abs(rel[:, 0] * D[n, 1] - rel[:, 1] * D[n, 0])
        bad[n] = not ((al > 0.15) & (al < 1.7) & (la < 0.35) & (np.abs(rel[:, 2]) < 0.6)).any()
    P, D = P[bad], np.c_[D[bad][:, :2], np.zeros(int(bad.sum()))]
    ok = inside(P) if len(P) else np.zeros(0, bool)
    return P[ok], D[ok]


def score(groups) -> float:
    return max(0.0, 100.0 - sum(COST[k] * len(v) for k, v in groups.items()))


def run(track, log=print, show=12):
    t0 = time.time()
    T = Track(track)
    g = {k: group(v) for k, v in check(T).items()}
    log(f"{track}: {score(g):.0f} / 100 ({time.time() - t0:.0f} s)")
    for k, v in g.items():
        if v:
            log(f"  {k}: {len(v)} places  " + "  ".join(f"({c[0]:.0f},{c[1]:.0f},{c[2]:.0f})x{n}" for c, n in v[:show]))
    return score(g), g


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
