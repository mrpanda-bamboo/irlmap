"""Finds every place where one can look through something: the back of a one-sided face (the game does not draw
it) seen from the streets or from a walk beside them, and holes in the ground.

usage: py tools/see_through.py <track | sec:name> [box=x0,y0,x1,y1] [n=40] [step=12]
Eyes stand every `step` m on everything drivable (car height and 3 m); rays go all round. A back face counts when
the next face that is drawn lies more than GAP behind it. Result grouped by place and mesh, worst first; also
cache/sim/<track>_see.json."""

from __future__ import annotations

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trackray import DRIVE, SEEN, Bvh, Track  # noqa: E402

GAP, FAR = 0.45, 60.0
SOLID = 16           # flag: drawn from both sides


def twins(T):
    """True for triangles that lie there twice, facing both ways."""
    P = T.pos[T.idx].astype(np.float64)
    c = np.round(P.mean(axis=1) * 50).astype(np.int64)
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    ln = np.linalg.norm(n, axis=1)
    n /= np.maximum(ln, 1e-12)[:, None]
    ar = np.round(ln * 200).astype(np.int64)
    key = (c[:, 0] * 73856093) ^ (c[:, 1] * 19349663) ^ (c[:, 2] * 83492791) ^ (ar * 2654435761)
    o = np.argsort(key, kind="stable")
    two = np.zeros(len(P), bool)
    for k in (1, 2, 3):
        a, b = o[:-k], o[k:]
        hit = (key[a] == key[b]) & ((n[a] * n[b]).sum(axis=1) < -0.9)
        two[a[hit]] = two[b[hit]] = True
    return two, n


def rays():
    out = []
    for el in (-50, -35, -22, -13, -7, -3, 1, 6, 13, 22, 35, 50, 70):
        m = max(8, int(56 * np.cos(np.radians(el))))
        az = (np.arange(m) + 0.37 * (el % 3)) * 2 * np.pi / m
        out.append(np.column_stack([np.cos(az) * np.cos(np.radians(el)), np.sin(az) * np.cos(np.radians(el)),
                                    np.full(m, np.sin(np.radians(el)))]))
    return np.concatenate(out)


def short(name):
    return re.sub(r"[-_]?\d+", "#", name)


def run(track, box=None, step=12.0, log=print):
    t0 = time.time()
    T = Track(track)
    two, nrm = twins(T)
    seen = (T.flag & SEEN) > 0
    # leaves, grass, glass, wires are meant to be thin
    thin = np.array([bool(re.search(r"tree|leaf|glass|wire|fence|railing|grass|paint|far", m[0])) for m in T.mesh])[T.of]
    bvh = Bvh(T.pos[T.idx], np.where(seen & ~thin, 1, 0).astype(np.uint8))
    P = T.pos[T.idx]
    road = np.array([m[0].startswith(("1ROAD", "1GRAVEL")) for m in T.mesh])[T.of]
    c = P[road].mean(axis=1)
    if box:
        c = c[(c[:, 0] > box[0]) & (c[:, 0] < box[2]) & (c[:, 1] > box[1]) & (c[:, 1] < box[3])]
    zc = np.floor(c[:, 2] / 4).astype(int)
    k = np.unique(np.column_stack([np.floor(c[:, :2] / step).astype(int), zc]), axis=0, return_index=True)[1]
    eyes = np.concatenate([c[k] + [0, 0, 1.2], c[k] + [0, 0, 3.0]])
    D = rays()
    found = defaultdict(list)
    n_rays = indoor = 0
    for a in range(0, len(eyes), 1500):
        E = eyes[a:a + 1500]
        O = np.repeat(E, len(D), axis=0)
        R = np.tile(D, (len(E), 1))
        n_rays += len(O)
        t, i, _ = bvh.cast(O, R, FAR, 1)
        # nothing under the horizon within reach: a hole in the ground
        void = (i < 0) & (R[:, 2] < -0.35)
        v = np.flatnonzero(void)
        if len(v):                       # (nothing at all below: the first ground within reach is looked for farther away)
            _, far, _ = T.cast(O[v], R[v], 600.0, SEEN)
            v = v[far < 0]
        for p, d in zip(O[v], R[v]):
            q = p + d * (1.6 / -d[2])
            found[(int(q[0] // 6), int(q[1] // 6), "(nothing below)")].append((*q, 1.0))
        hit = np.flatnonzero(i >= 0)
        back = hit[((nrm[i[hit]] * R[hit]).sum(axis=1) > 0.05) & ~two[i[hit]]]
        # an eye that mostly sees backs stands inside a house (paving runs in under it): not a place to look from
        share = np.bincount(back // len(D), minlength=len(E)) / np.maximum(np.bincount(hit // len(D), minlength=len(E)), 1)
        indoor += int((share > 0.3).sum())
        back = back[share[back // len(D)] <= 0.3]
        if not len(back):
            continue
        first, tri0 = t[back].copy(), i[back].copy()
        org, dr = O[back], R[back]
        at, open_ = first.copy(), np.ones(len(back), bool)
        gap = np.full(len(back), np.inf)
        for _ in range(6):
            w = np.flatnonzero(open_)
            if not len(w):
                break
            tt, ii, _ = bvh.cast(org[w] + dr[w] * (at[w] + 0.004)[:, None], dr[w], FAR, 1)
            miss = ii < 0
            at[w] += tt + 0.004
            front = ~miss & (((nrm[np.maximum(ii, 0)] * dr[w]).sum(axis=1) <= 0.0) | two[np.maximum(ii, 0)])
            gap[w[front]] = at[w[front]] - first[w[front]]
            open_[w[miss | front]] = False
        bad = gap > GAP
        q = org[bad] + dr[bad] * first[bad][:, None]
        for p, tr, g in zip(q, tri0[bad], gap[bad]):
            found[(int(p[0] // 6), int(p[1] // 6), short(T.mesh[T.of[tr]][0]) + " | " + T.mats[T.mesh[T.of[tr]][2]][0].name)].append((*p, min(g, 99)))
    rows = []
    for (_, _, m), v in found.items():
        v = np.array(v)
        rows.append({"mesh": m, "hits": len(v), "at": [round(float(x), 1) for x in np.median(v[:, :3], axis=0)]})
    rows.sort(key=lambda r: -r["hits"])
    log(f"== {T.dir.name}: {len(eyes)} eyes, {indoor} of them indoors, {n_rays / 1e6:.1f} M rays, {time.time() - t0:.0f} s; {len(rows)} see-through places, "
        f"{sum(r['hits'] for r in rows)} hits")
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        by[r["mesh"]][0] += 1
        by[r["mesh"]][1] += r["hits"]
    for m, (a, b) in sorted(by.items(), key=lambda e: -e[1][1])[:30]:
        log(f"   {b:7d} hits {a:5d} places  {m}")
    return rows


def main():
    kw = dict(a.split("=") for a in sys.argv[2:] if "=" in a)
    box = [float(v) for v in kw["box"].split(",")] if "box" in kw else None
    rows = run(sys.argv[1], box, float(kw.get("step", 12)))
    for r in rows[:int(kw.get("n", 40))]:
        print(f"   {r['hits']:5d}  ({r['at'][0]:.0f},{r['at'][1]:.0f},{r['at'][2]:.0f})  {r['mesh']}")
    out = Path(__file__).resolve().parent.parent / "cache" / "sim"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{sys.argv[1].replace(':', '_')}_see.json").write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
