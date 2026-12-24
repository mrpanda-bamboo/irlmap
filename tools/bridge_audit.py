"""What a driver trips over on bridges and squares, on a finished track (no game), about half a minute:
  pierce    something thin (pole, lamp, mast, wire, sign) comes up through a drivable surface or stands on one
  barrier   a solid wall between two drivable places at the same level (an invisible one, a lone kerb end)
  ledge     a drivable surface that steps more than 12 cm within 25 cm, both sides at least 1 m wide

usage: py tools/bridge_audit.py <track or sec:name> [box=x0,y0,x1,y1] [step=0.5]"""
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from track_sim import group                                      # noqa: E402
from trackray import DRIVE, ROAD, SEEN, WALL, Track              # noqa: E402

PAINT = ("rs_paint", "paint", "shadow", "rl_tram", "_rl_", "tree", "grass", "catwire", "rail_")


def surfaces(T, box, step):
    """Points on every road or paving level in the box: (n, 3), triangle."""
    xs, ys = np.arange(box[0], box[2], step), np.arange(box[1], box[3], step)
    X, Y = np.meshgrid(xs, ys)
    q = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, 900.0)])
    out, tri = [], []
    for _ in range(4):
        t, i, _ = T.cast(q, (0, 0, -1), 900.0, ROAD)
        k = i >= 0
        q = q[k]
        q[:, 2] -= t[k]
        out.append(q.copy())
        tri.append(i[k])
        q[:, 2] -= 1.5
    return np.concatenate(out), np.concatenate(tri)


def audit(T, box, step=0.5):
    P, tri = surfaces(T, box, step)
    found = []
    thin = np.array([not (m[0].startswith("1") or any(s in m[0] for s in PAINT)) for m in T.mesh])
    a = np.arange(0, 2 * np.pi, np.pi / 4)
    for up in (0.12, 0.5):
        o = P + [0, 0, up]
        for k in range(4):
            d = (np.cos(a[k]), np.sin(a[k]), 0)
            t, i, _ = T.cast(o, d, step * 1.45, SEEN)
            ok = (i >= 0) & thin[T.of[np.maximum(i, 0)]]
            for j in np.flatnonzero(ok):
                h = o[j] + np.array(d) * t[j]
                found.append(("pierce", h[0], h[1], up, T.name(i[j]), f"z{h[2]:.1f}"))
    road = np.array([re.match(r"1ROAD_(m-?\d|\d)", m[0]) is not None for m in T.mesh])     # (carriageways only)
    Q = P[road[T.of[tri]]]
    for k in range(8):
        d = np.array([np.cos(a[k]), np.sin(a[k]), 0])
        o = Q + [0, 0, 0.3]
        t, i, _ = T.cast(o, d, 1.0, WALL)
        hit = np.flatnonzero(i >= 0)
        if len(hit):
            far = Q[hit] + d * (t[hit][:, None] + 1.2)
            z, j = T.down(far, above=0.5, reach=1.0, want=ROAD)
            near, jn = T.down(Q[hit] - d * 1.2, above=0.5, reach=1.0, want=ROAD)
            ok = (j >= 0) & (jn >= 0) & (np.abs(z - Q[hit, 2]) < 0.4)
            ok &= road[T.of[np.maximum(j, 0)]] & road[T.of[np.maximum(jn, 0)]]
            for h in hit[ok]:
                q = Q[h] + d * t[h]
                found.append(("barrier", q[0], q[1], t[h], T.name(i[h]), f"z{Q[h, 2]:.1f}"))
        if k < 4:
            za, ia = T.down(Q + d * 0.25, above=1.6, reach=1.6, want=DRIVE)
            dz = za - Q[:, 2]
            zb, _ = T.down(Q + d * 1.25, above=1.6, reach=1.6, want=DRIVE)
            zc, _ = T.down(Q - d * 1.0, above=1.6, reach=1.6, want=DRIVE)
            ok = (np.abs(dz) > 0.12) & (np.abs(zb - za) < 0.12) & (np.abs(zc - Q[:, 2]) < 0.12) & road[T.of[np.maximum(ia, 0)]] & (ia >= 0)
            for h in np.flatnonzero(ok):
                found.append(("ledge", Q[h, 0], Q[h, 1], dz[h], T.name(ia[h]), f"z{Q[h, 2]:.1f}"))
    return found


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    for t in [a for a in sys.argv[1:] if "=" not in a]:
        T = Track(t)
        lo, hi = T.pos.min(axis=0), T.pos.max(axis=0)
        box = [float(v) for v in kw["box"].split(",")] if "box" in kw else [max(lo[0], -2100), max(lo[1], -2100), min(hi[0], 2100), min(hi[1], 2100)]
        f = audit(T, box, float(kw.get("step", 0.5)))
        g = group(f, 3.0)
        print(t, Counter(q[0] for q in g))
        for q in sorted(g, key=lambda q: (q[0], -q[4]))[:int(kw.get("n", 90))]:
            print("   {:8s} ({:8.1f}, {:8.1f})  {:6.2f}  {:4d} hits  {:36s} {}".format(*q))
