"""Tree placement from OSM forests, scrub, parks, tree rows and single trees."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .. import parallel
from ..geo import TILE
from . import roads as roads_mod


@dataclass
class TreeSet:
    pos: np.ndarray     # (k, 3) base point, local
    height: np.ndarray  # (k,) metres
    yaw: np.ndarray     # (k,)
    kind: np.ndarray    # (k,) 0 = conifer, 1 = broadleaf
    clear: np.ndarray | None = None   # (k,) distance from the trunk to the nearest road edge
    away: np.ndarray | None = None    # (k, 2) unit vector from that road towards the tree
    road_z: np.ndarray | None = None  # (k,) surface height of that road (NaN: none near)


CLEARANCE = 4.6   # no branch hangs over a carriageway below this height (Swiss clearance 4.5 m)


def drop(trees: TreeSet, remove: np.ndarray, why: str, log=print) -> TreeSet:
    """Trees without the ones flagged in remove."""
    if not remove.any():
        return trees
    k = ~remove
    log(f"Trees: {int(remove.sum())} removed {why}")
    return TreeSet(trees.pos[k], trees.height[k], trees.yaw[k], trees.kind[k],
                   None if trees.clear is None else trees.clear[k], None if trees.away is None else trees.away[k],
                   None if trees.road_z is None else trees.road_z[k])


def points_in_polygon(pts: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Even-odd rule. Points are sorted by y once; every ring edge only tests the points inside its
    y band (searchsorted), so the work is about points x crossings instead of points x edges."""
    pts = np.asarray(pts, float)
    n = len(pts)
    inside = np.zeros(n, bool)
    if n == 0 or len(ring) < 3:
        return inside
    order = np.argsort(pts[:, 1], kind="stable")
    ys, xs = pts[order, 1], pts[order, 0]
    x0, y0 = ring[:, 0].astype(float), ring[:, 1].astype(float)
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    lo = np.searchsorted(ys, np.minimum(y0, y1), "left")
    hi = np.searchsorted(ys, np.maximum(y0, y1), "left")
    cnt = hi - lo
    edges = np.nonzero(cnt)[0]
    crossings = np.zeros(n, np.int64)
    budget = 4_000_000
    start = 0
    csum = np.cumsum(cnt[edges])
    while start < len(edges):
        stop = int(np.searchsorted(csum, (csum[start - 1] if start else 0) + budget, "right"))
        stop = max(stop, start + 1)
        e = edges[start:stop]
        c = cnt[e]
        eid = np.repeat(e, c)
        first = np.repeat(np.cumsum(c) - c, c)
        k = lo[eid] + (np.arange(len(eid)) - first)
        dy = y1[eid] - y0[eid]
        xint = (x1[eid] - x0[eid]) * (ys[k] - y0[eid]) / dy + x0[eid]
        hit = xs[k] < xint
        crossings += np.bincount(k[hit], minlength=n)
        start = stop
    inside[order] = crossings % 2 == 1
    return inside


def _scatter(area, spacing, rng):
    lo = np.min([r.min(axis=0) for r in area.outers], axis=0)
    hi = np.max([r.max(axis=0) for r in area.outers], axis=0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], spacing), np.arange(lo[1], hi[1], spacing))
    cand = np.column_stack([gx.ravel(), gy.ravel()]) + rng.uniform(-0.45, 0.45, (gx.size, 2)) * spacing
    keep = np.zeros(len(cand), bool)
    for r in area.outers:
        keep |= points_in_polygon(cand, r)
    for r in area.inners:
        keep &= ~points_in_polygon(cand, r)
    return cand[keep]


CROWN = (0.27, 0.48)   # crown half width / height (conifer, broadleaf); the exporter draws them this wide


def _edge_distance(pts, roads, index, reach=40.0):
    """Distance from each point to the nearest carriageway edge (capped at reach), the unit
    vector from the nearest road point towards the point and that road's height there."""
    out = np.full(len(pts), reach)
    away = np.zeros((len(pts), 2))
    rz = np.full(len(pts), np.nan)
    if not len(pts):
        return out, away, rz
    cells = np.floor(pts / 64).astype(int)
    for key in set(map(tuple, cells)):
        m = np.all(cells == key, axis=1)
        sub = pts[m]
        x0, y0 = key[0] * 64, key[1] * 64
        d = np.full(len(sub), reach)
        a = np.zeros((len(sub), 2))
        z = np.full(len(sub), np.nan)
        for ri, si in index.near(x0 - reach, y0 - reach, x0 + 64 + reach, y0 + 64 + reach):
            r = roads[ri]
            t, dist, _ = roads_mod._project(sub, r.pts[si], r.pts[si + 1])
            better = dist - r.hw < d
            if better.any():
                q = r.pts[si] + t[better, None] * (r.pts[si + 1] - r.pts[si])
                v = sub[better] - q
                a[better] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
                d[better] = (dist - r.hw)[better]
                z[better] = (np.nan if r.z is None else r.z[si] + t[better] * (r.z[si + 1] - r.z[si]))
        out[m], away[m], rz[m] = d, a, z
    return out, away, rz


def _clear_of_roads(pts, roads, index, margin=2.5):
    ok = np.ones(len(pts), bool)
    if not len(pts):
        return ok
    cells = np.floor(pts / 64).astype(int)
    for key in set(map(tuple, cells)):
        m = np.all(cells == key, axis=1)
        sub = pts[m]
        x0, y0 = key[0] * 64, key[1] * 64
        bad = np.zeros(len(sub), bool)
        for ri, si in index.near(x0 - 1, y0 - 1, x0 + 65, y0 + 65):
            r = roads[ri]
            _, dist, _ = roads_mod._project(sub, r.pts[si], r.pts[si + 1])
            bad |= dist < r.hw + margin
        ok[np.where(m)[0][bad]] = False
    return ok


def _clear_job(shared, pts):
    roads, index = shared
    return _clear_of_roads(pts, roads, index)


def _edge_job(shared, pts):
    roads, index = shared
    return _edge_distance(pts, roads, index)


def _height_job(height, pts):
    return np.asarray(height(pts[:, 0], pts[:, 1]), float)


def settle(trees: TreeSet, tiles, log=print) -> TreeSet:
    """Tree bases on the FINISHED terrain mesh, at its lowest point within a metre of the trunk.
    The HeightField the trees were placed on is not what is drawn: roads, paving and the main-road
    caps lower the tiles afterwards (billboards floated up to 4.7 m beside a gravel road)."""
    from .validate import _tile_sampler   # (validate imports roads and trees; avoid an import cycle)
    if not len(trees.pos):
        return trees
    _, ground = _tile_sampler(tiles)
    ring = [(0.0, 0.0)] + [(math.cos(a), math.sin(a)) for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
    z = trees.pos[:, 2].copy()
    moved = 0
    for i, (x, y) in enumerate(trees.pos[:, :2]):
        zs = [ground(x + dx, y + dy) for dx, dy in ring]
        zs = [v for v in zs if v is not None]
        if zs:
            new = min(zs) - 0.2
            moved += abs(new - z[i]) > 0.3
            z[i] = new
    if moved:
        log(f"Trees: {moved} bases moved onto the finished terrain")
    pos = trees.pos.copy()
    pos[:, 2] = z
    return TreeSet(pos, trees.height, trees.yaw, trees.kind, trees.clear, trees.away, trees.road_z)


FOLIAGE_MARGIN = 1.0    # beyond the drawn edge: skirt and shoulder are drivable too


def _clear_foliage_job(shared, pos):
    roads, index, drawn = shared
    pos = pos.copy()
    moved = np.zeros(len(pos), bool)
    if not len(pos):
        return pos, moved
    lo, hi = pos[:, :2].min(axis=0), pos[:, :2].max(axis=0)
    cand = index.near(lo[0] - 1, lo[1] - 1, hi[0] + 1, hi[1] + 1)
    for _ in range(2):    # a vertex pushed off one road can land on the next one
        for ri, si in cand:
            r = roads[ri]
            if r.z is None or not (drawn[ri][si] and drawn[ri][si + 1]):
                continue
            a, b = r.pts[si], r.pts[si + 1]
            t, dist, off = roads_mod._project(pos[:, :2], a, b)
            fl = 0.0 if r.flare is None else r.flare[si] * (1 - t) + r.flare[si + 1] * t
            hw = r.hw + fl + FOLIAGE_MARGIN
            zr = r.z[si] + t * (r.z[si + 1] - r.z[si])
            # (3 m below a bridge deck a crown is under it, not on it)
            bad = (dist < hw) & (pos[:, 2] < zr + CLEARANCE) & (pos[:, 2] > zr - 3.0)
            if not bad.any():
                continue
            q = a + t[bad, None] * (b - a)
            v = pos[bad, :2] - q
            n = np.linalg.norm(v, axis=1)
            d = b - a
            side = np.column_stack([-d[1], d[0]]) / max(float(np.hypot(*d)), 1e-9) * np.where(off[bad] >= 0, 1.0, -1.0)[:, None]
            v = np.where(n[:, None] > 1e-6, v / np.maximum(n, 1e-9)[:, None], side)
            pos[bad, :2] = q + v * hw[bad, None] if np.ndim(hw) else q + v * hw
            moved |= bad
    return pos, moved


def clear_foliage(pos, roads, index, log=print, what="foliage"):
    """Hard rule on the finished tree meshes: no leaf vertex inside a drawn carriageway (+ skirt and
    0.3 m) lower than CLEARANCE above its surface; such vertices move straight out to the edge.
    The crown caps at placement only know the nearest road and the card centre lines: boughs and
    clusters still reached up to 3 m into the route (country road test, trees beside a bridge)."""
    if not len(pos):
        return pos
    drawn = [roads_mod.drawn(r) for r in roads]
    new, moved = parallel.by_cells(_clear_foliage_job, (roads, index, drawn), pos, cell=32.0)
    if moved.any():
        log(f"Trees: {int(moved.sum())} {what} vertices moved out of carriageways")
    return new


SURF_RES = 2.0          # surface model sampled every 2 m for trees missing in OSM
SURF_MIN, SURF_MAX = 4.0, 35.0   # object height above the ground counted as a tree crown
SURF_PEAK = 3           # a crown top is the highest point within +-3 samples (+-6 m)
SURF_ROUGH = 0.35       # crowns are rough (m of second difference); roofs and trucks are smooth
SURF_KEEP_OFF = 4.0     # no second tree this close to an OSM tree or row


def from_surface(dem, dsm, region, areas, building_rings, known=np.zeros((0, 2)), log=print):
    """Garden trees, park trees and hedgerow trees that OSM does not have, from the surface model
    (swissSURFACE3D minus swissALTI3D): crown tops that stand SURF_MIN.. above the ground, are
    rough like foliage (not a roof plane), not in a building footprint and not in a mapped forest
    (that has its own trees). Returns (xy (k, 2), height (k,))."""
    tiles = sorted(region.tiles)
    if not tiles:
        return np.zeros((0, 2)), np.zeros(0)
    n = int(TILE / SURF_RES)
    pad = SURF_PEAK + 1
    found, tall = [], []
    for (i, j) in tiles:
        ax = i * TILE + (np.arange(-pad, n + pad) + 0.5) * SURF_RES
        ay = j * TILE + (np.arange(-pad, n + pad) + 0.5) * SURF_RES
        gx, gy = np.meshgrid(ax, ay)
        try:
            h = np.asarray(dsm.sample(gx.ravel(), gy.ravel()), float) - np.asarray(dem.sample(gx.ravel(), gy.ravel()), float)
        except Exception:      # (no surface model here)
            continue
        h = np.nan_to_num(h.reshape(gx.shape), nan=0.0)
        # local maximum over a (2 SURF_PEAK + 1)^2 window
        k = SURF_PEAK
        H = np.pad(h, k, mode="edge")
        mx = np.max([H[k + dy:k + dy + h.shape[0], k + dx:k + dx + h.shape[1]]
                     for dy in range(-k, k + 1) for dx in range(-k, k + 1)], axis=0)
        lap = np.abs(4 * h - np.roll(h, 1, 0) - np.roll(h, -1, 0) - np.roll(h, 1, 1) - np.roll(h, -1, 1))
        # median over 5 x 5: a roof is smooth inside, only its edges are rough
        rough = np.median([np.roll(np.roll(lap, dy, 0), dx, 1) for dy in range(-2, 3) for dx in range(-2, 3)], axis=0)
        strict = np.all([h > np.roll(np.roll(h, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                         if dy or dx], axis=0)
        peak = (h >= mx - 1e-6) & strict & (h >= SURF_MIN) & (h <= SURF_MAX) & (rough > SURF_ROUGH)
        peak[:pad], peak[-pad:], peak[:, :pad], peak[:, -pad:] = False, False, False, False
        if peak.any():
            found.append(np.column_stack([gx[peak], gy[peak]]))
            tall.append(h[peak])
    if not found:
        return np.zeros((0, 2)), np.zeros(0)
    xy, ht = np.concatenate(found), np.concatenate(tall)
    out = np.zeros(len(xy), bool)
    for a in areas:     # mapped forest and scrub: trees there already
        t = a.tags
        if not a.outers or not (t.get("landuse") == "forest" or t.get("natural") in ("wood", "scrub")):
            continue
        for ring in a.outers:
            lo, hi = ring.min(axis=0), ring.max(axis=0)
            m = np.all((xy >= lo) & (xy <= hi), axis=1)
            if m.any():
                idx = np.flatnonzero(m)
                out[idx[points_in_polygon(xy[idx], ring)]] = True
    for ring in building_rings:
        lo, hi = ring.min(axis=0) - 1.5, ring.max(axis=0) + 1.5
        m = np.all((xy >= lo) & (xy <= hi), axis=1)
        if m.any():
            idx = np.flatnonzero(m)
            out[idx[points_in_polygon(xy[idx], ring)]] = True
            # (and a crown top within 1.5 m of a wall is usually the roof edge or a chimney)
            for a_, b_ in zip(ring[:-1], ring[1:]):
                _, dist, _ = roads_mod._project(xy[idx], a_, b_)
                out[idx[dist < 1.5]] = True
    if len(known):
        cell = np.floor(known / SURF_KEEP_OFF).astype(int)
        occupied = set(map(tuple, cell))
        mine = np.floor(xy / SURF_KEEP_OFF).astype(int)
        for k_, c in enumerate(mine):
            if any((c[0] + dx, c[1] + dy) in occupied for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                out[k_] = True
    xy, ht = xy[~out], ht[~out]
    log(f"Trees: {len(xy)} crowns found in the surface model (not in OpenStreetMap)")
    return xy, ht


class BuildingMask:
    """Where the building meshes stand (roofs and walls seen from above, 0.5 m raster), grown by
    `margin`: footprints from OSM or the swissBUILDINGS3D ground polygon are often metres off the
    real walls, so trees placed against them stood inside houses."""
    RES, BLOCK = 0.5, 64.0

    def __init__(self, chunks, margin=1.0):
        from PIL import Image, ImageDraw
        self.blocks = {}
        n = int(self.BLOCK / self.RES)
        tris_by_block = {}
        for mesh, (ox, oy) in chunks:
            for mat, part in mesh.parts.items():
                if mat.startswith("irl_d_") or not part.indices:
                    continue
                P = np.asarray(part.positions, float)[:, :2] + (ox, oy)
                T = P[np.asarray(part.indices, int)]
                lo = np.floor((T.min(axis=1) - margin) / self.BLOCK).astype(int)
                hi = np.floor((T.max(axis=1) + margin) / self.BLOCK).astype(int)
                for k in range(len(T)):
                    for bx in range(lo[k, 0], hi[k, 0] + 1):
                        for by in range(lo[k, 1], hi[k, 1] + 1):
                            tris_by_block.setdefault((bx, by), []).append(T[k])
        grow = max(1, int(round(margin / self.RES)))
        for key, tris in tris_by_block.items():
            img = Image.new("1", (n, n), 0)
            d = ImageDraw.Draw(img)
            x0, y0 = key[0] * self.BLOCK, key[1] * self.BLOCK
            for t in tris:
                q = [((x - x0) / self.RES, (y - y0) / self.RES) for x, y in t]
                d.polygon(q, fill=1, outline=1)
            m = np.asarray(img, bool)
            for _ in range(grow):
                g = m.copy()
                g[1:] |= m[:-1]; g[:-1] |= m[1:]; g[:, 1:] |= m[:, :-1]; g[:, :-1] |= m[:, 1:]
                m = g
            self.blocks[key] = m

    def inside(self, xy):
        xy = np.atleast_2d(np.asarray(xy, float))
        out = np.zeros(len(xy), bool)
        keys = np.floor(xy / self.BLOCK).astype(int)
        for key in set(map(tuple, keys)):
            m = self.blocks.get(key)
            if m is None:
                continue
            sel = np.flatnonzero((keys[:, 0] == key[0]) & (keys[:, 1] == key[1]))
            ij = ((xy[sel] - np.array(key) * self.BLOCK) / self.RES).astype(int).clip(0, m.shape[0] - 1)
            out[sel] = m[ij[:, 1], ij[:, 0]]
        return out


def place(areas, single, rows, region, roads, index, height, building_rings,
          spacing=6.0, max_trees=150000, seed=3, log=print, measured=None) -> TreeSet:
    """measured: (xy, height) of trees found in the surface model (from_surface): placed with their
    measured height (broadleaf, as garden trees mostly are)."""
    rng = np.random.default_rng(seed)
    pts, kinds = [], []
    for a in areas:
        t = a.tags
        forest = t.get("landuse") == "forest" or t.get("natural") == "wood"
        sparse = t.get("natural") in ("scrub", "heath") or t.get("leisure") == "park"
        if not (forest or sparse) or not a.outers:
            continue
        p = _scatter(a, spacing if forest else spacing * 2.2, rng)
        if not forest:
            p = p[rng.random(len(p)) < 0.45]
        leaf = t.get("leaf_type")
        p_conifer = 0.85 if leaf == "needleleaved" else (0.15 if leaf == "broadleaved" else 0.6)
        if not forest:
            p_conifer = 0.15
        pts.append(p)
        kinds.append((rng.random(len(p)) > p_conifer).astype(np.int8))
    extra = [single] if len(single) else []
    for row in rows:
        seg = np.linalg.norm(np.diff(row, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        k = max(2, int(s[-1] / 9))
        t = np.linspace(0, s[-1], k)
        extra.append(np.column_stack([np.interp(t, s, row[:, 0]), np.interp(t, s, row[:, 1])]))
    if extra:
        e = np.concatenate(extra)
        pts.append(e)
        kinds.append(np.ones(len(e), np.int8))
    meas = [np.full(len(p), np.nan) for p in pts]
    if measured is not None and len(measured[0]):
        mx, mh = measured
        pts.append(np.asarray(mx, float))
        # tall narrow crowns in the Alps are mostly spruces; garden and field trees broadleaf
        kinds.append(np.where((np.asarray(mh) > 20) & (rng.random(len(mh)) < 0.5), 0, 1).astype(np.int8))
        meas.append(np.asarray(mh, float))
    if not pts:
        return TreeSet(np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0, np.int8))
    xy = np.concatenate(pts)
    kind = np.concatenate(kinds)
    hm = np.concatenate(meas)
    ok = region.contains(xy[:, 0], xy[:, 1]) if len(xy) else np.zeros(0, bool)
    xy, kind, hm = xy[ok], kind[ok], hm[ok]
    ok = parallel.by_cells(_clear_job, (roads, index), xy)
    xy, kind, hm = xy[ok], kind[ok], hm[ok]
    if building_rings and len(xy):
        inside = np.zeros(len(xy), bool)
        for ring in building_rings:
            lo, hi = ring.min(axis=0) - 1, ring.max(axis=0) + 1
            m = np.all((xy >= lo) & (xy <= hi), axis=1)
            if m.any():
                idx = np.where(m)[0]
                inside[idx[points_in_polygon(xy[idx], ring)]] = True
        xy, kind, hm = xy[~inside], kind[~inside], hm[~inside]
    if len(xy) > max_trees:
        keep = rng.choice(len(xy), max_trees, replace=False)
        xy, kind, hm = xy[keep], kind[keep], hm[keep]
    h = np.where(kind == 0, rng.uniform(15, 26, len(xy)), rng.uniform(10, 19, len(xy)))
    h = np.where(np.isnan(hm), h, hm)
    # Crowns may reach a little over the road, never across it: trees at the roadside are smaller,
    # the ones that would end up as bushes are left out.
    edge, away, road_z = parallel.by_cells(_edge_job, (roads, index), xy)
    # (the billboard is as wide at road height as at its widest; assetto._tree_arrays narrows the
    # cards of trees closer than this to the drawn edge, the 3D crowns are capped per bough)
    frac = np.where(kind == 0, CROWN[0], CROWN[1]) * 1.12
    h = np.minimum(h, (edge + 1.0) / frac)
    big = h >= 7.0
    xy, kind, h, edge, away, road_z = xy[big], kind[big], h[big], edge[big], away[big], road_z[big]
    # (cell by cell: the road influence on the height looks at the roads near the points only)
    z = parallel.by_cells(_height_job, height, xy) if len(xy) else np.zeros(0)
    log(f"Trees: {len(xy)} placed")
    return TreeSet(np.column_stack([xy, z - 0.2]), h, rng.uniform(0, 2 * math.pi, len(xy)), kind, edge, away, road_z)


def tree_tile_key(x, y):
    return int(math.floor(x / TILE)), int(math.floor(y / TILE))
