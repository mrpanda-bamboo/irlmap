"""What lies on or hangs low over a drivable surface of a finished track?

Rasterises every drivable triangle (1ROAD_ / 1GRAVEL_, no kerb or walk, no steep skirts) of all kn5 files to a
0.5 m top-height grid, then tests every triangle of every other mesh (objects, roadside, bridges, signs ...):
sample points that stand over a road cell between LOW and HIGH metres above it count. Hits are grouped into
spots (8 m cells) and listed with the mesh names, so a roof slab on a bridge, a floating part or a sign in the
lane shows up with its place.

usage: py tools/on_road_check.py <track folder or id> [low=0.15] [high=3.8] [nopave] [all] [filter substrings ...]
       all: list every spot (default the 60 biggest)
       nopave: only road ribbons count (not squares / parking = 1ROAD_paved_*)
       x = east, y = north (track local frame, as probe_spot uses)."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from irlmap.export import kn5  # noqa: E402

TRACKS = Path(r"C:\Program Files (x86)\Steam\steamapps\common\assettocorsa\content\tracks")
EDGE = 0.4     # m: a point counts only if the road also lies this far around it (walls at the edge do not)
SKIP = ("curb", "walk", "kerb", "ballast", "bslope")
# things that may be over a road on purpose: paint, lights, trees are allowed to overhang higher than HIGH only
IGNORE_NAME = ("bwslab",)    # map-edge closure blocks stand across the road on purpose
IGNORE_MAT = ("rs_paint", "paint", "_glass", "tl_", "lamp", "shadow")


def _meshes(track: Path):
    for f in sorted(track.glob("*.kn5")):
        _, _, mats, root = kn5.read(str(f))
        for nd, _ in kn5.walk(root):
            if nd.cls != 2 or nd.verts is None or not len(nd.indices):
                continue
            q = np.array(nd.verts["pos"], float)
            q = np.column_stack([q[:, 0], -q[:, 2], q[:, 1]])
            yield f.name, nd.name, mats[nd.material].name, q[np.array(nd.indices, int).reshape(-1, 3)]


def _samples(T, step=0.4):
    edge = np.max(np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2), axis=1)
    kk = np.clip(np.ceil(edge / step).astype(int), 1, 60)
    pts, own = [], []
    for k in np.unique(kk):
        g = np.arange(k + 1)
        u, v = np.meshgrid(g, g)
        m = u + v <= k
        u, v = u[m] / k, v[m] / k
        sel = np.flatnonzero(kk == k)
        t = T[sel]
        pts.append(((1 - u - v)[None, :, None] * t[:, None, 0] + u[None, :, None] * t[:, None, 1]
                    + v[None, :, None] * t[:, None, 2]).reshape(-1, 3))
        own.append(np.repeat(sel, len(u)))
    return np.concatenate(pts), np.concatenate(own)


class RoadSurface:
    """Drivable triangles in 2 m cells; heights(pts) -> list of road heights exactly under each point."""
    CELL = 2.0

    def __init__(self, meshes, nopave=False, prefixes=("1ROAD_", "1GRAVEL_")):
        tris = []
        for _, name, mat, T in meshes:
            if not name.startswith(prefixes) or any(s in name.lower() for s in SKIP):
                continue
            if nopave and "paved" in name:
                continue
            n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            flat = np.abs(n[:, 2]) > 0.75 * np.linalg.norm(n, axis=1) + 1e-12
            tris.append(T[flat])
        self.T = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
        lo = np.floor(self.T[:, :, :2].min(1) / self.CELL).astype(int)
        hi = np.floor(self.T[:, :, :2].max(1) / self.CELL).astype(int)
        self.cells = defaultdict(list)
        for k in range(len(self.T)):
            for cx in range(lo[k, 0], hi[k, 0] + 1):
                for cy in range(lo[k, 1], hi[k, 1] + 1):
                    self.cells[(cx, cy)].append(k)
        self.cells = {k: np.array(v) for k, v in self.cells.items()}

    def covers(self, lo, hi):
        x0, y0 = np.floor(lo / self.CELL).astype(int)
        x1, y1 = np.floor(hi / self.CELL).astype(int)
        if (x1 - x0 + 1) * (y1 - y0 + 1) > 2000:
            return True
        return any((cx, cy) in self.cells for cx in range(x0, x1 + 1) for cy in range(y0, y1 + 1))

    def over(self, P, low, high):
        """Per point: (hit, road z) where a road triangle lies under it between low and high below."""
        hit = np.zeros(len(P), bool)
        zr = np.full(len(P), np.nan)
        keys = np.floor(P[:, :2] / self.CELL).astype(int)
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        ks = keys[order]
        cut = np.flatnonzero(np.any(np.diff(ks, axis=0) != 0, axis=1)) + 1
        for grp in np.split(order, cut):
            ids = self.cells.get(tuple(keys[grp[0]]))
            if ids is None:
                continue
            T = self.T[ids]
            a = T[:, 0]
            v0 = T[:, 1, :2] - a[:, :2]
            v1 = T[:, 2, :2] - a[:, :2]
            den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            ok = np.abs(den) > 1e-12
            den = np.where(ok, den, 1.0)
            v2 = P[grp, None, :2] - a[None, :, :2]
            u = (v2[..., 0] * v1[None, :, 1] - v1[None, :, 0] * v2[..., 1]) / den
            v = (v0[None, :, 0] * v2[..., 1] - v2[..., 0] * v0[None, :, 1]) / den
            inside = ok[None] & (u >= 0) & (v >= 0) & (u + v <= 1)
            z = a[None, :, 2] + u * (T[None, :, 1, 2] - a[None, :, 2]) + v * (T[None, :, 2, 2] - a[None, :, 2])
            dz = P[grp, None, 2] - z
            m = inside & (dz > low) & (dz < high)
            h = m.any(axis=1)
            hit[grp] = h
            zz = np.where(m, z, np.nan)
            with np.errstate(all="ignore"):
                zr[grp[h]] = np.nanmax(zz[h], axis=1)
        return hit, zr


def check(track: Path, low=0.15, high=3.8, filters=(), nopave=False):
    meshes = list(_meshes(track))
    rs = RoadSurface(meshes, nopave)
    spots = defaultdict(lambda: defaultdict(int))
    where = {}
    for fname, name, mat, T in meshes:
        if name.startswith("1ROAD_") or name.startswith("1GRAVEL_") or name.startswith("1GROUND_"):
            continue
        if any(s in mat for s in IGNORE_MAT) or any(s in name for s in IGNORE_NAME):
            continue
        label = f"{fname}:{name}|{mat}"
        if filters and not any(s in label for s in filters):
            continue
        lo, hi = T[:, :, :2].min(1), T[:, :, :2].max(1)
        keep = np.array([rs.covers(lo[k], hi[k]) for k in range(len(T))])
        if not keep.any():
            continue
        P, _ = _samples(T[keep])
        hit, zr = rs.over(P, low, high)
        for dx, dy in ((EDGE, 0), (-EDGE, 0), (0, EDGE), (0, -EDGE)):   # not just at the road's edge
            if hit.any():
                h2, _ = rs.over(P[hit] + np.array([dx, dy, 0.0]), low - 0.3, high + 0.3)
                hit[np.flatnonzero(hit)[~h2]] = False
        for p, z in zip(P[hit], zr[hit]):
            key = (int(p[0] // 8), int(p[1] // 8))
            spots[key][label] += 1
            where.setdefault(key, (p[0], p[1], z, p[2] - z))
    rows = sorted(spots.items(), key=lambda kv: -sum(kv[1].values()))
    return rows, where


def main():
    a = sys.argv[1:]
    if not a:
        print(__doc__)
        return
    track = Path(a[0]) if Path(a[0]).exists() else TRACKS / a[0]
    nums = []
    while len(a) > 1 and a[1].replace(".", "", 1).isdigit() and len(nums) < 2:
        nums.append(float(a.pop(1)))
    low, high = (nums + [0.15, 3.8][len(nums):])[:2]
    nopave = "nopave" in a
    rows, where = check(track, low, high, [f for f in a[1:] if f not in ("nopave", "all")], nopave)
    print(f"{len(rows)} spots with something {low}-{high} m over a drivable surface")
    limit = None if "all" in a else 60
    for key, labels in rows[:limit]:
        x, y, zr, dz = where[key]
        print(f"({x:8.1f}, {y:8.1f}) road z {zr:7.2f} +{dz:4.2f}  " +
              ", ".join(f"{k} x{v}" for k, v in sorted(labels.items(), key=lambda kv: -kv[1])[:4]))


if __name__ == "__main__":
    main()
