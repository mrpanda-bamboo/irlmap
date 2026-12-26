"""Finds houses one can look into: from points in the air all round, the first face a ray meets must never be the
inner side of a wall or roof.

A place counts as see-through when that inner side is not drawn either (the game shows what lies behind).

usage: py tools/house_holes.py <track | sec:name> [n=30] [step=14]
Prints the worst places (x, y, z, hits, mesh) and writes cache/sim/<track>_houses.json."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from see_through import twins  # noqa: E402
from trackray import SEEN, Bvh, Track  # noqa: E402

DIRS = 160          # rays per eye
FAR = 45.0


def _twins(Q, m, keep):
    class Part:
        pos, idx = Q.reshape(-1, 3), np.arange(len(Q) * 3).reshape(-1, 3)
    t, k = twins(Part)
    n = np.zeros((m, 3))
    n[keep] = k
    return t, n


def run(track, step=14.0, log=print):
    t0 = time.time()
    T = Track(track)
    name = [m[0] for m in T.mesh]
    body = np.array([bool(re.match(r"1WALL_b-?\d", n)) for n in name])[T.of]
    shell = np.array([bool(re.match(r"1WALL_b-?\d.*irl_(wall|roof)", n)) for n in name])[T.of]
    copy = np.array([n.startswith("inside") for n in name])[T.of]       # (the inner sides themselves)
    thin = np.array([bool(re.search(r"tree|leaf|wire|grass|paint|bfar", n)) for n in name])[T.of]
    seen = (T.flag & SEEN) > 0
    P = T.pos[T.idx].astype(np.float64)
    keep = np.flatnonzero(seen & ~thin & ~copy)
    two = np.zeros(len(P), bool)
    two[keep], n = _twins(P[keep], len(P), keep)
    base = np.r_[P[:, 0, :2].mean(axis=0), 0.0]
    bvh = Bvh((P[keep] - base).astype(np.float32), np.ones(len(keep), np.uint8))
    def keys(Q):
        v = np.sort(np.ascontiguousarray(np.round(Q * 50).astype(np.int64)) @ np.array([1, 1 << 21, 1 << 42]), axis=1)
        return v[:, 0] * 31 + v[:, 1] * 1009 + v[:, 2] * 65537
    drawn_in = np.isin(keys(P - base), keys(P[copy & seen] - base))        # faces with their inner side drawn too
    c = P[body].mean(axis=1)
    if not len(c):
        return [], 0
    # eyes: over and between the houses, where the sky is free above
    k = np.unique(np.floor(c[:, :2] / step).astype(int), axis=0)
    k = np.unique(np.concatenate([k + d for d in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]), axis=0)
    xy = (k + 0.5) * step
    t, i, _ = bvh.cast(np.column_stack([xy, np.full(len(xy), 3000.0)]) - base, (0, 0, -1), 1e4)
    top = np.where(i >= 0, 3000.0 - t, np.nan)
    ok = np.isfinite(top)
    eyes = np.concatenate([np.column_stack([xy[ok], top[ok] + h]) for h in (1.7, 5.0, 11.0)])
    g = np.arange(DIRS) + 0.5
    z = 0.45 - 1.4 * g / DIRS
    a = g * np.pi * (3 - np.sqrt(5)) * 2
    r = np.sqrt(1 - z * z)
    D = np.column_stack([r * np.cos(a), r * np.sin(a), z])
    found = {}
    for a0 in range(0, len(eyes), 4000):
        E = eyes[a0:a0 + 4000]
        O, d = np.repeat(E, len(D), axis=0), np.tile(D, (len(E), 1))
        t, i, _ = bvh.cast(O - base, d, FAR)
        h = np.flatnonzero(i >= 0)
        i = keep[i[h]]
        bad = shell[i] & ~two[i] & ((n[i] * d[h]).sum(axis=1) > 0.02)
        for j, p in zip(i[bad], (O[h] + d[h] * t[h][:, None])[bad]):
            found.setdefault(tuple(np.round(p / 4).astype(int)), []).append((p, int(j)))
    out = sorted(((len(v), *np.round(np.mean([p for p, _ in v], axis=0), 1).tolist(), name[T.of[v[0][1]]])
                  for v in found.values()), reverse=True)
    clear = sorted(((len(w), *np.round(np.mean([p for p, _ in w], axis=0), 1).tolist(), name[T.of[w[0][1]]])
                    for v in found.values() if (w := [q for q in v if not drawn_in[q[1]]])), reverse=True)
    log(f"== {track}: {len(eyes)} eyes, SEE-THROUGH at {len(clear)} places ({sum(o[0] for o in clear)} rays); the inner side of "
        f"a wall seen at {len(out)} places, {time.time() - t0:.0f} s")
    return clear, len(eyes)


def main():
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    for track in [a for a in sys.argv[1:] if "=" not in a]:
        out, eyes = run(track, float(kw.get("step", 14)))
        for o in out[:int(kw.get("n", 30))]:
            print(f"   {o[0]:5d}  ({o[1]:8.1f}, {o[2]:8.1f}, {o[3]:6.1f})  {o[4]}")
        f = Path(__file__).resolve().parent.parent / "cache" / "sim" / f"{track.replace('sec:', 'sec_')}_houses.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"eyes": eyes, "places": out}))


if __name__ == "__main__":
    main()
