"""Second road check, on the finished track files: is the drivable surface continuous?

Every drivable triangle (1ROAD_*, 1GRAVEL_*, not kerbs/footways) is rasterised top-down into a 0.2 m
height grid (topmost surface wins, as the car sees it). A step is where the height between two
neighbouring cells jumps by more than STEP compared with the slope on both sides, i.e. a kink or
ledge that a wheel feels. Steps are grouped into spots and listed with their position.

usage: py tools/surface_check.py <track folder> [out.json]"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from irlmap import parallel  # noqa: E402
from irlmap.export import kn5  # noqa: E402

RES = 0.2          # grid (m)
STEP = 0.035       # m: jump beyond the local slope that counts as a step
CELL = 64.0        # work unit (m)
SKIP = ("1ROAD_kerb", "1ROAD_curb", "1ROAD_walk")
MAX_GRADE = 0.4   # steeper triangles are skirts
EDGE = 3          # cells kept clear of the drivable area's edge


def drivable(track: Path):
    """All drivable triangles as (n, 3, 3) arrays in local x/north/z, with a mesh-name id each."""
    tris, ids, names = [], [], []
    for f in sorted(track.glob("*.kn5")):
        _, _, mats, root = kn5.read(str(f))
        for nd, _ in kn5.walk(root):
            if nd.cls != 2 or nd.verts is None or not len(nd.indices):
                continue
            if not nd.name.startswith(("1ROAD_", "1GRAVEL_")) or nd.name.startswith(SKIP):
                continue
            p = np.array(nd.verts["pos"], float)
            p = np.column_stack([p[:, 0], -p[:, 2], p[:, 1]])
            t = p[np.array(nd.indices, int).reshape(-1, 3)]
            # skirts (the steep strips from a road edge down to the ground) are not driven on
            nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            t = t[np.hypot(nrm[:, 0], nrm[:, 1]) < MAX_GRADE * np.abs(nrm[:, 2])]
            tris.append(t)
            ids.append(np.full(len(t), len(names), np.int32))
            names.append(f"{nd.name}|{mats[nd.material].name}")
    return np.concatenate(tris), np.concatenate(ids), names


def _raster(shared, cell):
    """Top height grid of one work cell (with a 2-cell border) -> step cells inside it."""
    tris, ids = shared
    ci, cj = cell
    x0, y0 = ci * CELL - 2 * RES, cj * CELL - 2 * RES
    n = int(round(CELL / RES)) + 4
    lo, hi = tris[:, :, :2].min(1), tris[:, :, :2].max(1)
    sel = (hi[:, 0] >= x0) & (lo[:, 0] <= x0 + n * RES) & (hi[:, 1] >= y0) & (lo[:, 1] <= y0 + n * RES)
    T, I = tris[sel], ids[sel]
    Z = np.full((n, n), -np.inf)
    W = np.full((n, n), -1, np.int32)
    if not len(T):
        return []
    edge = np.max(np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2)[:, :], axis=1)
    k_all = np.clip(np.ceil(edge / (RES * 0.5)).astype(int), 1, 80)
    for k in np.unique(k_all):
        m = k_all == k
        a = np.arange(k + 1)
        u, v = np.meshgrid(a, a)
        keep = u + v <= k
        u, v = u[keep] / k, v[keep] / k
        w = 1 - u - v
        t = T[m]
        P = (w[None, :, None] * t[:, None, 0] + u[None, :, None] * t[:, None, 1] + v[None, :, None] * t[:, None, 2])
        P = P.reshape(-1, 3)
        own = np.repeat(I[m], len(u))
        c = np.floor((P[:, 0] - x0) / RES).astype(int)
        r = np.floor((P[:, 1] - y0) / RES).astype(int)
        ok = (c >= 0) & (c < n) & (r >= 0) & (r < n)
        c, r, z, own = c[ok], r[ok], P[ok, 2], own[ok]
        flat = r * n + c
        Zf = Z.ravel()
        np.maximum.at(Zf, flat, z)
        top = z >= Zf[flat] - 1e-6
        W.ravel()[flat[top]] = own[top]
    out = []
    has = np.isfinite(Z)
    # only the inside of the drivable area: the outer 0.6 m of an edge rolls down to the ground
    for _ in range(EDGE):
        e = has.copy()
        e[1:] &= has[:-1]; e[:-1] &= has[1:]; e[:, 1:] &= has[:, :-1]; e[:, :-1] &= has[:, 1:]
        has = e
    for axis in (0, 1):
        Zs = Z if axis == 1 else Z.T
        Hs = has if axis == 1 else has.T
        Ws = W if axis == 1 else W.T
        d = np.diff(Zs, axis=1)                       # d[:, i] = Z[i+1] - Z[i]
        ok = Hs[:, :-1] & Hs[:, 1:]
        # slope on both sides: d[i-1] and d[i+1]
        dl = np.full_like(d, np.nan); dr = np.full_like(d, np.nan)
        dl[:, 1:] = np.where(ok[:, :-1], d[:, :-1], np.nan)
        dr[:, :-1] = np.where(ok[:, 1:], d[:, 1:], np.nan)
        ref = np.where(np.isnan(dl), dr, np.where(np.isnan(dr), dl, 0.5 * (dl + dr)))
        jump = np.abs(d - ref)
        # a real ledge: this cell pair jumps, its neighbours follow the slope
        bad = ok & ~np.isnan(ref) & (jump > STEP) & (np.abs(d) > STEP)
        rr, cc = np.nonzero(bad)
        for r_, c_ in zip(rr, cc):
            if axis == 1:
                row, col, row2, col2 = r_, c_, r_, c_ + 1
            else:
                row, col, row2, col2 = c_, r_, c_ + 1, r_
            # inside this work cell only (the border belongs to the neighbours)
            if not (2 <= row < n - 2 and 2 <= col < n - 2):
                continue
            out.append((x0 + (col + 0.5) * RES, y0 + (row + 0.5) * RES, float(jump[r_, c_]), float(d[r_, c_]),
                        int(Ws[r_, c_]), int(Ws[r_, c_ + 1])))
    return out


def check(track: Path):
    tris, ids, names = drivable(track)
    lo, hi = tris[:, :, :2].min((0, 1)), tris[:, :, :2].max((0, 1))
    cells = [(i, j) for i in range(int(np.floor(lo[0] / CELL)), int(np.floor(hi[0] / CELL)) + 1)
             for j in range(int(np.floor(lo[1] / CELL)), int(np.floor(hi[1] / CELL)) + 1)]
    # only cells that hold road triangles
    cen = tris[:, :, :2].mean(1)
    occupied = {(int(a), int(b)) for a, b in np.floor(cen / CELL).astype(int)}
    cells = [c for c in cells if c in occupied]
    res = parallel.pmap_shared(_raster, (tris, ids), cells, chunksize=4)
    pts = [p for r in res for p in r]
    spots = _group(pts, names)
    return spots, len(tris)


def _group(pts, names, gap=1.5):
    """Step cells within `gap` m of each other form one spot."""
    if not pts:
        return []
    P = np.array([(p[0], p[1]) for p in pts])
    parent = list(range(len(P)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    key = {}
    for k, p in enumerate(P):
        key.setdefault((int(p[0] // gap), int(p[1] // gap)), []).append(k)
    for (gx, gy), ks in key.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for b in key.get((gx + dx, gy + dy), ()):
                    for a in ks:
                        if np.hypot(*(P[a] - P[b])) <= gap:
                            ra, rb = find(a), find(b)
                            if ra != rb:
                                parent[ra] = rb
    groups = {}
    for k in range(len(P)):
        groups.setdefault(find(k), []).append(k)
    spots = []
    for g in groups.values():
        jumps = np.array([pts[k][2] for k in g])
        worst = g[int(np.argmax(jumps))]
        meshes = sorted({names[i] for k in g for i in (pts[k][4], pts[k][5]) if i >= 0})
        spots.append({"x": round(float(P[g, 0].mean()), 1), "y": round(float(P[g, 1].mean()), 1),
                      "cells": len(g), "max_cm": round(float(jumps.max()) * 100, 1),
                      "worst": [round(pts[worst][0], 1), round(pts[worst][1], 1)], "meshes": meshes[:6]})
    spots.sort(key=lambda s: -s["max_cm"] * np.sqrt(s["cells"]))
    return spots


if __name__ == "__main__":
    track = Path(sys.argv[1])
    spots, n = check(track)
    print(f"{track.name}: {n} drivable triangles, {len(spots)} step spots "
          f"({sum(s['max_cm'] >= 5 for s in spots)} >= 5 cm, {sum(s['max_cm'] >= 10 for s in spots)} >= 10 cm)")
    for s in spots[:40]:
        print(f"  ({s['x']:8.1f} {s['y']:8.1f})  {s['max_cm']:5.1f} cm  {s['cells']:4d} cells  {' / '.join(s['meshes'])}")
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(spots, indent=1), encoding="utf-8")
