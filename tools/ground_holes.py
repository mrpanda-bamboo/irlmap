"""Finds holes in the land: from points over the streets, the first face a ray meets must never be the underside of the
ground, of asphalt or of concrete that is not drawn from there (the game shows the sky through it).

usage: py tools/ground_holes.py <track | sec:name> ... [n=20] [eyes=9000] [box=x0,x1,y0,y1]
Prints the worst places (rays, x, y, z, mesh) and writes cache/sim/<track>_ground.json."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from house_holes import _twins  # noqa: E402
from trackray import ROAD, SEEN, Bvh, Track  # noqa: E402

DIRS = 140
FAR = 70.0
CELL = 5.0


def run(track, eyes=9000, box=None, log=print):
    t0 = time.time()
    T = Track(track)
    name = [m[0] for m in T.mesh]
    of = lambda rx: np.array([bool(re.search(rx, n)) for n in name])[T.of]
    thin = of(r"tree|leaf|wire|grass|paint|bfar|far_|hedge|railing|glass|^1WALL_b-?\d")
    copy = of(r"^inside")
    land = of(r"^1GROUND|^1ROAD|^1GRAVEL|^apron|concrete|tunnel")
    P = T.pos[T.idx].astype(np.float64)
    seen = (T.flag & SEEN) > 0
    solid = np.flatnonzero(seen & ~of(r"tree|leaf|wire|grass|paint|hedge|railing|glass"))
    look = np.flatnonzero(seen & ~thin & ~copy & land)
    two = np.zeros(len(P), bool)
    two[look], n = _twins(P[look], len(P), look)
    base = np.r_[P[:, 0, :2].mean(axis=0), 0.0]

    def keys(Q):
        v = np.sort(np.ascontiguousarray(np.round(Q * 50).astype(np.int64)) @ np.array([1, 1 << 21, 1 << 42]), axis=1)
        return v[:, 0] * 31 + v[:, 1] * 1009 + v[:, 2] * 65537
    two |= np.isin(keys(P - base), keys(P[copy & seen] - base))
    watch = np.zeros(len(P), bool)
    watch[look] = True
    bvh = Bvh((P[solid] - base).astype(np.float32), np.ones(len(solid), np.uint8))
    # eyes: over asphalt, where the sky is free or the next surface is well above
    up = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    c = P.mean(axis=1)
    k = ((T.flag & ROAD) > 0) & (up[:, 2] > 0.8 * np.linalg.norm(up, axis=1)) & (up[:, 2] > 0.1)
    if box:
        k &= (c[:, 0] > box[0]) & (c[:, 0] < box[1]) & (c[:, 1] > box[2]) & (c[:, 1] < box[3])
    k = np.flatnonzero(k)
    _, one = np.unique(np.floor(c[k, :2] / 6.0).astype(int), axis=0, return_index=True)
    k = np.random.default_rng(3).permutation(k[one])[:eyes]
    free, hit, _ = bvh.cast(c[k] + [0, 0, 0.3] - base, (0, 0, 1), 14.0)       # (nothing between street and eye: 14 m
    free = np.where(hit >= 0, free + 0.3, np.inf)                              # over a tunnel's lane is inside the hill)
    E = np.concatenate([(c[k] + [0, 0, h])[free > h + 0.2] for h in (1.5, 6.0, 14.0)])
    t, i, _ = bvh.cast(E - base, (0, 0, -1), 20.0)          # (not under or inside something)
    E = E[(i >= 0) & (up[solid[np.maximum(i, 0)], 2] > 0)]
    g = np.arange(DIRS) + 0.5
    z = 0.55 - 1.2 * g / DIRS
    a = g * np.pi * (3 - np.sqrt(5)) * 2
    r = np.sqrt(1 - z * z)
    D = np.column_stack([r * np.cos(a), r * np.sin(a), z])
    found = {}
    for a0 in range(0, len(E), 4000):
        e = E[a0:a0 + 4000]
        O, d = np.repeat(e, len(D), axis=0), np.tile(D, (len(e), 1))
        t, i, _ = bvh.cast(O - base, d, FAR)
        h = np.flatnonzero(i >= 0)
        i = solid[i[h]]
        bad = watch[i] & ~two[i] & ((n[i] * d[h]).sum(axis=1) > 0.03)
        for j, p, eye in zip(i[bad], (O[h] + d[h] * t[h][:, None])[bad], O[h][bad]):
            found.setdefault(tuple(np.floor(p / CELL).astype(int)), []).append((p, int(j), eye))
    out = []
    for v in found.values():
        q = np.round(np.mean([p for p, _, _ in v], axis=0), 1).tolist()
        nm, cnt = np.unique([name[T.of[j]] for _, j, _ in v], return_counts=True)
        out.append((len(v), *q, str(nm[cnt.argmax()]),
                    np.round(np.median([e for _, _, e in v], axis=0), 1).tolist()))
    out.sort(reverse=True)
    log(f"== {track}: {len(E)} eyes, {len(E) * DIRS / 1e6:.1f} M rays, undersides seen at {len(out)} places "
        f"({sum(o[0] for o in out)} rays, {sum(o[0] >= 10 for o in out)} places with 10 or more), {time.time() - t0:.0f} s")
    return out


def main():
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    box = tuple(float(v) for v in kw["box"].split(",")) if "box" in kw else None
    for track in [a for a in sys.argv[1:] if "=" not in a]:
        out = run(track, int(kw.get("eyes", 9000)), box)
        for o in out[:int(kw.get("n", 20))]:
            print(f"   {o[0]:5d}  ({o[1]:8.1f}, {o[2]:8.1f}, {o[3]:6.1f})  {o[4]}  seen from {o[5]}")
        f = Path(__file__).resolve().parent.parent / "cache" / "sim" / f"{track.replace('sec:', 'sec_')}_ground.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
