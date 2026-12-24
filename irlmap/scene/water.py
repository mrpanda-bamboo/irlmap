"""Rivers and lakes as real water: a surface mesh at the water level with Custom Shaders Patch's water
shader (reflections, moving waves, [Material_Water] in the track's ext_config), and the ground under it
lowered into a bed, so the aerial photo of the water is no longer what you see.

Water areas: OSM natural=water (also water=river/lake/...), waterway=riverbank, landuse=reservoir/basin,
and the cadastral survey's water land cover (AV Gewaesser.*) where it was loaded.
The level comes from swissALTI3D itself (the terrain model is the water surface over water), smoothed
over the water only (normalised Gaussian), so rivers keep their slope and lakes come out flat."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..geo import TILE
from ..mesh import Mesh

CELL = 2.0          # m raster of the water mask / level field and of the surface mesh
SIGMA = 12.0        # m: smoothing of the level over the water
DEPTH = 1.6         # m: bed below the surface in the middle
SHORE = 6.0         # m: from the shore line the bed falls to DEPTH over this distance
EDGE_DROP = 0.25    # m: at the shore line itself the ground lies this far under the water
OVERLAP = 1         # cells: the surface reaches this far beyond the mapped shore (hidden under the bank)
BELOW = 0.06        # m: the surface lies this far under the terrain model's water height
NEAR = 3             # m: ground this near the mapped shore and no higher than FLOOD over the water is water
FLOOD = 0.25
SOFT = 2.2          # raster steps (1 m): blur of the shore line
BANK = 2.4          # m beside the water the ground is shaped into an even bank
BANK_SLOPE = 1.5    # its rise per metre (a quay wall higher than that keeps its height behind it)
MIN_AREA = 40.0     # m2: smaller ponds stay ground
WATER_TAGS = {("natural", "water"), ("waterway", "riverbank"), ("landuse", "reservoir"), ("landuse", "basin"),
              ("water", "river"), ("water", "lake"), ("water", "pond"), ("water", "canal"), ("water", "reservoir")}
SKIP_WATER = {"wastewater", "fish_pass", "lock", "moat"}


def _is_water(tags) -> bool:
    if tags.get("water") in SKIP_WATER or tags.get("covered") == "yes" or tags.get("tunnel") not in (None, "no"):
        return False
    if tags.get("landuse") == "basin" and tags.get("basin") in ("infiltration", "detention", "retention"):
        return False
    return any(tags.get(k) == v for k, v in WATER_TAGS)


def _ring_area(r):
    x, y = r[:, 0], r[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygons(areas, av=None):
    """[(outer ring, [inner rings])] of every water area."""
    out = []
    for a in areas:
        if not _is_water(a.tags):
            continue
        for o in a.outers:
            o = np.asarray(o, float)
            if len(o) >= 3 and _ring_area(o) >= MIN_AREA:
                out.append((o, [np.asarray(i, float) for i in a.inners if len(i) >= 3]))
    if av is not None:
        for art, polys in getattr(av, "polys", {}).items():
            if not str(art).startswith("Gewaesser"):
                continue
            for p in polys:
                outer, holes = (p if isinstance(p, tuple) else (p, []))
                outer = np.asarray(outer, float)
                if len(outer) >= 3 and _ring_area(outer) >= MIN_AREA:
                    out.append((outer, [np.asarray(h, float) for h in holes]))
    return out


def _blur(a, sigma_cells):
    """Separable Gaussian blur (edges: zero padding)."""
    r = max(1, int(3 * sigma_cells))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_cells) ** 2)
    k /= k.sum()
    pad = np.pad(a, ((r, r), (0, 0)))
    a = sum(k[i] * pad[i:i + a.shape[0]] for i in range(2 * r + 1))
    pad = np.pad(a, ((0, 0), (r, r)))
    return sum(k[i] * pad[:, i:i + a.shape[1]] for i in range(2 * r + 1))


class Water:
    """Water mask, level and bed depth on a CELL raster over the region."""

    def __init__(self, areas, region, dem, av=None, log=print):
        self.polys = polygons(areas, av)
        self.ok = bool(self.polys)
        if not self.ok:
            log("Water: none")
            return
        ii = [i for i, _ in region.tiles]
        jj = [j for _, j in region.tiles]
        self.x0, self.y0 = min(ii) * TILE, min(jj) * TILE
        W = int(round((max(ii) + 1 - min(ii)) * TILE / CELL))
        H = int(round((max(jj) + 1 - min(jj)) * TILE / CELL))
        self.W, self.H = W, H
        img = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(img)

        def px(r):
            return [((x - self.x0) / CELL, (y - self.y0) / CELL) for x, y in r]
        for outer, holes in self.polys:
            d.polygon(px(outer), fill=255)
        for outer, holes in self.polys:
            for h in holes:
                d.polygon(px(h), fill=0)
        self.mask = np.asarray(img) > 127                       # [row = y, col = x]
        if not self.mask.any():
            self.ok = False
            log("Water: none in the map")
            return
        # signed distance to the shore line (m, + = water) from a blurred 1 m mask: smooth, so the bank
        # meets the water in a line instead of the terrain grid's saw teeth
        big = Image.new("L", (2 * W, 2 * H), 0)
        d2 = ImageDraw.Draw(big)
        for k_, fill in ((0, 255), (1, 0)):
            for poly in self.polys:
                for r_ in ([poly[0]] if k_ == 0 else poly[1]):
                    d2.polygon([((x - self.x0) / CELL * 2, (y - self.y0) / CELL * 2) for x, y in r_], fill=fill)
        self._big = big
        # distance to the shore in whole cells (repeated erosion, up to SHORE)
        steps = int(np.ceil(SHORE / CELL))
        depth = np.zeros(self.mask.shape, np.float32)
        cur = img
        for k in range(steps):
            cur = cur.filter(ImageFilter.MinFilter(3))
            depth += (np.asarray(cur) > 127)
        self.fade = depth / steps                                # 0 at the shore .. 1 inside
        # level: terrain model heights over the water, smoothed over the water only
        ys, xs = np.nonzero(self.mask)
        zc = dem.sample(self.x0 + (xs + 0.5) * CELL, self.y0 + (ys + 0.5) * CELL)
        good = np.isfinite(zc)
        z = np.zeros(self.mask.shape)
        w = np.zeros(self.mask.shape)
        z[ys[good], xs[good]] = zc[good]
        w[ys[good], xs[good]] = 1.0
        s = SIGMA / CELL
        zs, ws = _blur(z, s), _blur(w, s)
        # (a wide second pass fills the overlap ring and small gaps with nearby water levels)
        zs2, ws2 = _blur(z, 3 * s), _blur(w, 3 * s)
        with np.errstate(invalid="ignore", divide="ignore"):
            lev = np.where(ws > 1e-3, zs / ws, np.where(ws2 > 1e-4, zs2 / ws2, np.nan))
        self.level = lev - BELOW
        # The mapped shore is a metre or two off the quay wall in the terrain model; the strip between lay
        # at water level and the wall itself cut the water in the grid's saw teeth. Low ground beside the
        # mapped water belongs to it: the line then follows the foot of the wall.
        big = self._big
        ring = (np.asarray(big.filter(ImageFilter.MaxFilter(2 * NEAR + 1))) > 127) & (np.asarray(big) <= 127)
        ys, xs = np.nonzero(ring)
        px_, py_ = self.x0 + (xs + 0.5) * CELL / 2, self.y0 + (ys + 0.5) * CELL / 2
        lv = self.level[np.minimum(ys // 2, H - 1), np.minimum(xs // 2, W - 1)]
        zr = dem.sample(px_, py_)
        with np.errstate(invalid="ignore"):
            low = np.isfinite(zr) & np.isfinite(lv) & (zr < lv + BELOW + FLOOD)
        full = np.array(big)
        full[ys[low], xs[low]] = 255
        big = Image.fromarray(full)
        del self._big
        self.soft = np.asarray(big.filter(ImageFilter.GaussianBlur(SOFT)))
        wet = np.asarray(big.resize((W, H), Image.BOX)) > 0
        self.mask = self.mask | (np.asarray(big.resize((W, H), Image.BOX)) > 127)
        grow = Image.fromarray((wet * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * OVERLAP + 1))
        self.surface = (np.asarray(grow) > 127) & np.isfinite(self.level)
        area = self.mask.sum() * CELL * CELL
        log(f"Water: {len(self.polys)} areas, {area / 1e4:.1f} ha surface")

    def _cells(self, x, y):
        cx = np.floor((np.asarray(x) - self.x0) / CELL).astype(int)
        cy = np.floor((np.asarray(y) - self.y0) / CELL).astype(int)
        ok = (cx >= 0) & (cy >= 0) & (cx < self.W) & (cy < self.H)
        return np.clip(cx, 0, self.W - 1), np.clip(cy, 0, self.H - 1), ok

    def inside(self, x, y):
        if not self.ok:
            return np.zeros(np.shape(x), bool)
        cx, cy, ok = self._cells(x, y)
        return ok & self.mask[cy, cx]

    def level_at(self, x, y):
        """Water level at one point, None on land."""
        if not self.ok:
            return None
        cx, cy, ok = self._cells(x, y)
        if not ok or float(self.shore(x, y)) <= 0.0 or not np.isfinite(self.level[cy, cx]):
            return None
        return float(self.level[cy, cx])

    def shore(self, x, y):
        """Signed distance to the shore line in m (+ = water), good for about +-1.5 m around it."""
        u = (np.asarray(x, float) - self.x0) / CELL * 2 - 0.5
        v = (np.asarray(y, float) - self.y0) / CELL * 2 - 0.5
        h, w = self.soft.shape
        iu, iv = np.clip(np.floor(u).astype(int), 0, w - 2), np.clip(np.floor(v).astype(int), 0, h - 2)
        fu, fv = np.clip(u - iu, 0, 1), np.clip(v - iv, 0, 1)
        S = self.soft
        s = (S[iv, iu] * (1 - fu) + S[iv, iu + 1] * fu) * (1 - fv) + (S[iv + 1, iu] * (1 - fu) + S[iv + 1, iu + 1] * fu) * fv
        return (s / 255.0 - 0.5) * SOFT * 2.507

    def lower(self, x, y, z, hold=None):
        """Ground heights z at x, y with the river / lake bed cut in and an even bank along the shore.
        hold: 0..1 where a road holds the ground (no bank cut there)."""
        if not self.ok:
            return z
        cx, cy, ok = self._cells(x, y)
        m = ok & self.mask[cy, cx] & np.isfinite(self.level[cy, cx])
        z0 = z
        sd = self.shore(x, y)
        bank = np.isfinite(self.level[cy, cx]) & ok & (sd > -BANK) & (sd < 0.6)
        if not (m.any() or bank.any()):
            return z
        line = np.where(sd > 0, self.level[cy, cx] - 0.8 * sd, self.level[cy, cx] - BANK_SLOPE * sd)
        cut = np.where(bank, np.minimum(z, line), z)
        if hold is not None:
            cut = z + (cut - z) * (1.0 - np.clip(hold, 0.0, 1.0))
        z = np.where(m, z, cut)
        bed = self.level[cy, cx] - EDGE_DROP - (DEPTH - EDGE_DROP) * self.fade[cy, cx]
        # (cells at the line itself: the smooth line decides, not the 2 m raster)
        bed = np.where(bank, np.minimum(z0, line), np.minimum(z0, bed))
        return np.where(m, bed, z)

    def mesh(self, bridges_over=None) -> Mesh:
        """The water surface: one quad per surface cell, corner heights = mean level of the cells
        around the corner (a smooth sheet), world UVs every 8 m."""
        out = Mesh()
        if not self.ok:
            return out
        lv = np.where(self.surface, self.level, np.nan)
        pad = np.pad(lv, 1, constant_values=np.nan)
        stack = np.stack([pad[:-1, :-1], pad[:-1, 1:], pad[1:, :-1], pad[1:, 1:]])
        cnt = np.isfinite(stack).sum(axis=0)
        corner = np.where(cnt > 0, np.nansum(stack, axis=0) / np.maximum(cnt, 1), np.nan)   # (H + 1, W + 1)
        part = out.part("irl_water")
        ys, xs = np.nonzero(self.surface)
        index = {}

        def vid(i, j):
            k = (i, j)
            if k not in index:
                x, y = self.x0 + i * CELL, self.y0 + j * CELL
                index[k] = len(part.positions)
                part.positions.append((x, y, float(corner[j, i])))
                part.normals.append((0.0, 0.0, 1.0))
                part.uvs.append((x / 8.0, y / 8.0))
            return index[k]
        for j, i in zip(ys, xs):
            a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            part.indices.append((a, b, c))           # counter-clockwise seen from above (Z up)
            part.indices.append((a, c, d))
        return out


ROAD_REACH, ROAD_FREE = 6.0, 0.15       # m beside a street / below its surface


def off_roads(mesh, roads) -> int:
    """Water never stands over a street on the ground: a steep brook's level, evened out along its bed, reached
    1.4 m above the village street beside it (country road test). Such triangles are left out; returns how many."""
    from . import roads as R
    drawn = [r for r in roads if r.z is not None and not r.bridge and not r.tunnel and len(r.pts) > 1
             and (r.keep is None or r.keep.any())]
    gone = 0
    for part in mesh.parts.values():
        if not len(part.indices) or not drawn:
            continue
        P = np.asarray(part.positions, float)
        lo, hi = P[:, :2].min(axis=0) - 20, P[:, :2].max(axis=0) + 20
        bad = np.zeros(len(P), bool)
        cell = 16.0
        key = np.floor(P[:, :2] / cell).astype(int)
        cells = {}
        for i, k in enumerate(map(tuple, key)):
            cells.setdefault(k, []).append(i)
        for r in drawn:
            if (r.pts.max(axis=0) < lo).any() or (r.pts.min(axis=0) > hi).any():
                continue
            on = R.driven(r) if r.keep is not None else np.ones(len(r.pts), bool)
            reach = r.hw + ROAD_REACH
            k = np.floor(r.pts / cell).astype(int)
            for c in set(map(tuple, k)):
                near = [i for a in (-1, 0, 1) for b in (-1, 0, 1) for i in cells.get((c[0] + a, c[1] + b), ())]
                here = np.flatnonzero((k == c).all(axis=1) & on)
                if not near or not len(here):
                    continue
                near = np.array(near)
                d = np.hypot(P[near, None, 0] - r.pts[None, here, 0], P[near, None, 1] - r.pts[None, here, 1])
                j = d.argmin(axis=1)
                m = np.arange(len(near))
                bad[near] |= (d[m, j] < reach) & (P[near, 2] > r.z[here[j]] - ROAD_FREE)
        tri = np.asarray(part.indices, int).reshape(-1, 3)
        drop = bad[tri].any(axis=1)
        gone += int(drop.sum())
        if drop.any():
            part.indices[:] = [tuple(t) for t in tri[~drop].tolist()]
    return gone
