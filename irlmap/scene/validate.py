"""Automatic road checks on every build, with repairs where they are safe.

1. Profiles: vertical kinks (bumps you would feel in the car) are smoothed away,
   except where a road is pinned to a more important one at a junction.
2. Terrain: the ground mesh must stay below the road surface everywhere on the
   carriageway; offending ground vertices are pushed down.
3. Junctions: road ends must meet the surface of the road they join, and no carriageway may lie
   visibly on top of another one (stacked surfaces show their edges as little walls).
4. Route: the chosen route must be covered by road surface without gaps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .. import parallel
from ..geo import TILE
from . import roads as R

KINK = 0.02          # max change of grade per metre (vertical curve radius 50 m)
STEEP = 0.25         # report grades above 25 %
POKE = 0.02          # ground may not rise above the road surface by more than this
STEP = 0.05          # max height step where a road meets another one
GAP = 2.0            # route gap length (m) that counts as a defect
PIN_GUARD = 8        # metres around pinned points that profile repair leaves alone


@dataclass
class Report:
    km: float = 0.0
    roads: int = 0
    kinks_found: int = 0
    kinks_left: int = 0
    max_grade: float = 0.0
    steep_m: int = 0
    ground_fixed: int = 0
    ground_left: int = 0
    junction_steps: int = 0
    route_gaps: int = 0
    overlap_steps: int = 0
    covered: int = 0          # vertices of a lesser road above a more important carriageway
    cleared: int = 0          # terrain/paving/verge vertices pushed under a main road (see clear_main_roads)
    walls_found: int = 0      # collision triangles standing in a carriageway (see walls_in_roads)
    walls_cut: int = 0        # ... pieces of them cut out as the last resort
    walls_left: int = 0       # ... still there after the cut (must be 0)
    level_cliffs: int = 0     # points where a carriageway lies 1 m or more under another one, no wall between
    low_clearance: int = 0    # crossings under a bridge deck with less than roads.CLEAR headroom
    paint_cut: int = 0        # painted triangles standing up or hanging in the air, taken out (scene/paint.py)
    paint_left: int = 0       # ... still there (must be 0)
    lane_steps: int = 0       # places where two lanes side by side meet in a step without a wall (roads.side_steps)
    min_headroom: float | None = None   # smallest headroom over a road crossing under a deck (m)
    notes: list = field(default_factory=list)
    spots: list = field(default_factory=list)      # [kind, x, y, road, OSM way, size in m]: where the checks failed

    @property
    def ok(self) -> bool:
        return (self.kinks_left == 0 and self.ground_left == 0 and self.junction_steps == 0
                and self.route_gaps == 0 and self.covered == 0
                and self.level_cliffs == 0 and self.low_clearance == 0 and self.walls_left == 0
                and self.paint_left == 0 and self.lane_steps == 0)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["ok"] = self.ok
        return d


def _spot(rep, kind, p, r, size):
    if len(rep.spots) < 400:
        rep.spots.append([kind, round(float(p[0]), 1), round(float(p[1]), 1), int(getattr(r, "idx", -1)),
                          int(getattr(r, "id", 0) or 0), round(float(size), 3)])


def _kinks(z):
    return np.where(np.abs(np.diff(z, 2)) > KINK)[0] + 1


MINOR = 4            # roads up to this priority may be reshaped to stay below MINOR_GRADE
MINOR_GRADE = 0.28
MINOR_MOVE = 2.5     # ... but never moved further than this from the ground's own profile (m)


def _relax(z, fixed, minor):
    """A profile whose bumps the local smoothing could not take out (a long tight crest, or a driveway that
    drops off the road it leaves at 40-60 %): the points in `fixed` keep their height, the rest is smoothed
    over longer and longer waves until no kink is left. Minor ways also get a grade limit counted from their
    fixed points: a cliff beside the road above becomes a ramp."""
    base = z.copy()
    if minor and fixed.any():
        s = np.arange(len(z)) * R.STEP
        k = np.flatnonzero(fixed)
        d = np.abs(s[:, None] - s[None, k]) * MINOR_GRADE
        lo, hi = (z[None, k] - d).max(axis=1), (z[None, k] + d).min(axis=1)
        mid = 0.5 * (lo + hi)                          # (fixed points further apart than the limit allows)
        lo, hi = np.minimum(lo, mid), np.maximum(hi, mid)
        base = np.where(fixed, z, np.clip(z, lo, hi))
        base = z + np.clip(base - z, -MINOR_MOVE, MINOR_MOVE)
    w = np.where(fixed, 1e5, 1.0)
    best = base
    for wave in (12.0, 18.0, 27.0, 40.0, 60.0):
        zs = R.whittaker(base, (wave / (2 * np.pi)) ** 4, w)
        zs[fixed] = z[fixed]
        best = zs
        k = _kinks(zs)
        if not (~fixed[k]).any():
            break
    return best


def repair_profiles(roads, rep: Report):
    """Smooth local bumps in the height profiles (before the terrain is built)."""
    for r in roads:
        if r.bridge or r.z is None or len(r.z) < 9:
            continue
        guard = np.zeros(len(r.z), bool)
        if r.pinned is not None and r.pinned.any():
            idx = np.where(r.pinned)[0]
            for a, b in zip(idx[:-1], idx[1:]):
                if b - a <= 1:
                    guard[a:b + 1] = True
            for k in idx:
                guard[max(0, k - PIN_GUARD):k + PIN_GUARD + 1] = True
        # ends joined to the next OSM piece of the street: smoothing one piece alone moves its end
        # away from the neighbour's (a step at the joint)
        if r.chain and len(r.chain) > 1:
            pos = [k for k, (rj, _) in enumerate(r.chain) if roads[rj] is r]
            if pos:
                k, rev = pos[0], r.chain[pos[0]][1]
                first, last = (len(r.z) - 1, 0) if rev else (0, len(r.z) - 1)
                for end, joined in ((first, k > 0), (last, k < len(r.chain) - 1)):
                    if joined:
                        guard[max(0, end - PIN_GUARD):end + PIN_GUARD + 1] = True
        found = [k for k in _kinks(r.z) if not guard[k]]
        rep.kinks_found += len(found)
        for _ in range(6):
            bad = [k for k in _kinks(r.z) if not guard[k]]
            if not bad:
                break
            mask = np.zeros(len(r.z), bool)
            for k in bad:
                mask[max(0, k - 6):k + 7] = True
            mask &= ~guard
            zs = R.smooth_1d(r.z, 2.5)
            # Feather the repair so it does not create new kinks at its borders.
            wgt = np.convolve(mask.astype(float), np.ones(7) / 7, mode="same")
            r.z = r.z + wgt * (zs - r.z)
        minor = r.priority <= MINOR and not r.on_route and not r.ring and not r.tunnel
        fixed = guard.copy() if not minor else (r.pinned.copy() if r.pinned is not None else np.zeros(len(r.z), bool))
        if minor:           # joints with the next piece of the street
            fixed[[0, 1, -2, -1]] |= guard[[0, 1, -2, -1]]
        steep = minor and bool((np.abs(np.diff(r.z))[~(fixed[1:] & fixed[:-1])] > (MINOR_GRADE + 0.04) * R.STEP).any())
        if steep or any(not guard[k] for k in _kinks(r.z)):
            r.z = _relax(r.z, fixed, minor)
        left = [k for k in _kinks(r.z) if not guard[k]]
        rep.kinks_left += len(left)
        for k in left:
            _spot(rep, "bump", r.pts[k], r, abs(r.z[k + 1] - 2 * r.z[k] + r.z[k - 1]))


def _grade_stats(roads, rep: Report):
    for r in roads:
        if r.z is None or len(r.z) < 2 or r.priority < 4:   # tracks and driveways are often steep
            continue
        g = np.abs(np.diff(r.z)) / R.STEP
        rep.max_grade = max(rep.max_grade, float(np.percentile(g, 99)) if len(g) > 20 else float(g.max()))
        rep.steep_m += int((g > STEEP).sum())
    rep.km = sum(len(r.pts) for r in roads) * R.STEP / 1000
    rep.roads = len(roads)


class GroundSampler:
    """Exact height of the triangulated terrain mesh (same diagonals as terrain._grid) at a point,
    None outside. Plain data, so it can be sent to worker processes."""

    def __init__(self, grids):
        self.grids = {k: (t.res, z) for k, (t, z) in grids.items()}

    def __call__(self, x, y):
        i, j = int(np.floor(x / TILE)), int(np.floor(y / TILE))
        g = self.grids.get((i, j))
        if g is None:
            return None
        res, z = g
        u, v = (x - i * TILE) / res, (y - j * TILE) / res
        c, r = min(int(u), z.shape[1] - 2), min(int(v), z.shape[0] - 2)
        fu, fv = u - c, v - r
        za, zb, zc, zd = z[r, c], z[r, c + 1], z[r + 1, c], z[r + 1, c + 1]
        if (r + c) % 2 == 0:   # diagonal a-d
            return za + fu * (zb - za) + fv * (zd - zb) if fu >= fv else za + fv * (zc - za) + fu * (zd - zc)
        if fu + fv <= 1:       # diagonal b-c
            return za + fu * (zb - za) + fv * (zc - za)
        return zd + (1 - fu) * (zc - zd) + (1 - fv) * (zb - zd)


def _tile_sampler(tiles):
    """(grids {tile: (tile, z grid)} sharing the tiles' heights, GroundSampler)."""
    grids = {}
    for t in tiles:
        n = int(round(TILE / t.res)) + 1
        grids[(t.i, t.j)] = (t, t.positions[:n * n, 2].reshape(n, n))      # (then: tunnels.hill_caps' points)
    return grids, GroundSampler(grids)


def check_ground(tiles, roads, index, rep: Report):
    """Ground must stay under the carriageway; push offending vertices down.

    Where carriageways overlap (junctions), the higher road surface is the visible one and the
    ground follows it, so points pinned to another road or covered by another road's ground target
    are not defects."""
    grids, sample = _tile_sampler(tiles)

    def pokes():
        out = []
        for r in roads:
            if r.bridge or r.z is None:
                continue
            d = np.gradient(r.pts, axis=0)
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            left = np.column_stack([-d[:, 1], d[:, 0]])
            for i in np.where(r.keep & ~r.pinned)[0][::2]:
                for o in (-0.85 * r.hw, 0.0, 0.85 * r.hw):
                    p = r.pts[i] + left[i] * o
                    zt = sample(p[0], p[1])
                    if zt is None:
                        continue
                    zs = float(r.cross_z(np.array([i]), np.array([[o]]))[0, 0])
                    if zt > zs + POKE:
                        w, target = R.ground_influence(roads, index, p[None, 0], p[None, 1])
                        if w[0] >= 0.999 and target[0] > zs - R.SINK + POKE:
                            continue   # ground follows an overlapping road that lies higher here
                        out.append((p, zs))
        return out

    # Vertices on tile borders exist once per tile that shares them: lower them together.
    shared = {}
    for key, (t, z) in grids.items():
        n = z.shape[0]
        for rr in range(n):
            for cc in ((0, n - 1) if 0 < rr < n - 1 else range(n)):
                x, y = key[0] * TILE + cc * t.res, key[1] * TILE + rr * t.res
                shared.setdefault((round(x * 100), round(y * 100)), []).append((key, rr, cc))

    def lower(key, rr, cc, zmax):
        t, z = grids[key]
        if z[rr, cc] <= zmax:
            return
        n = z.shape[0]
        if 0 < rr < n - 1 and 0 < cc < n - 1:
            z[rr, cc] = zmax
        else:
            x, y = key[0] * TILE + cc * t.res, key[1] * TILE + rr * t.res
            for k2, r2, c2 in shared.get((round(x * 100), round(y * 100)), [(key, rr, cc)]):
                z2 = grids[k2][1]
                z2[r2, c2] = min(z2[r2, c2], zmax)
        rep.ground_fixed += 1

    for _ in range(3):
        bad = pokes()
        if not bad:
            break
        for p, zs in bad:
            i, j = int(np.floor(p[0] / TILE)), int(np.floor(p[1] / TILE))
            t, z = grids[(i, j)]
            n = z.shape[0]
            c0, r0 = int((p[0] - i * TILE) / t.res), int((p[1] - j * TILE) / t.res)
            for rr in range(max(0, r0 - 1), min(n, r0 + 3)):
                for cc in range(max(0, c0 - 1), min(n, c0 + 3)):
                    lower((i, j), rr, cc, zs - R.SINK)
        _resnap_edges(grids)
    for t, z in grids.values():
        t.positions[:, 2] = z.ravel()
    rep.ground_left = len(pokes())


def _resnap_edges(grids):
    """A fine tile's border next to a coarser tile must lie on the coarse edge (straight between
    the coarse vertices), or a crack opens after either side was lowered."""
    for (i, j), (t, z) in grids.items():
        n = z.shape[0]
        for di, dj, line in ((-1, 0, lambda: z[:, 0]), (1, 0, lambda: z[:, -1]),
                             (0, -1, lambda: z[0, :]), (0, 1, lambda: z[-1, :])):
            nb = grids.get((i + di, j + dj))
            if nb is None or nb[0].res <= t.res:
                continue
            k = int(round(nb[0].res / t.res))
            e = line()                       # a view into z
            for m in range(0, n - 1, k):
                a, b = e[m], e[min(m + k, n - 1)]
                for q in range(1, min(k, n - 1 - m)):
                    e[m + q] = a + (b - a) * q / k


def check_junctions(roads, index, rep: Report):
    """Road ends (as built, roads.section) must sit on the visible surface of the road they join."""
    for ri, r in enumerate(roads):
        if r.bridge or r.z is None:
            continue
        for end in (0, len(r.pts) - 1):
            if not r.keep[end]:
                continue
            xy, z = R.section(roads, index, ri, np.array([end]), np.array([0.0]))
            zo = R.owner_surface(roads, index, ri, xy.reshape(-1, 2))[0]
            if not np.isnan(zo) and abs(float(z[0, 0]) - zo) > STEP:
                rep.junction_steps += 1


def check_overlaps(roads, index, rep: Report, tol=0.05):
    """Count road surface points (as built, see roads.section) that lie more than tol above another,
    more important carriageway they overlap: stacked surfaces show their edges as little walls.
    Grade-separated crossings (more than 1 m apart) do not count."""
    unit = np.array([-1.0, 0.0, 1.0])
    for ri, r in enumerate(roads):
        if r.bridge or r.z is None:
            continue
        keep = r.keep & (np.ones(len(r.pts), bool) if r.paved is None else ~r.paved)
        idx = np.flatnonzero(keep)[::2]
        if not len(idx):
            continue
        xy, z = R.section(roads, index, ri, idx, unit)
        zo = R.owner_surface(roads, index, ri, xy.reshape(-1, 2), skip=R._parted(r, idx, 3)) + 0.01
        dz = z.ravel() - zo
        rep.overlap_steps += int(((dz > tol) & (dz < R.WARP_MAX)).sum())
    check_levels(roads, rep)
    for x, y, step, ri, _, n in R.side_steps(roads):
        if step > 0.2 and n >= 8:
            rep.lane_steps += 1
            _spot(rep, "lane step", (x, y), roads[ri], step)


def check_levels(roads, rep: Report):
    """Two-level overlaps as built (with the level cuts): points of a carriageway that another drawn
    carriageway covers LEVEL_MIN or more above or below it, where that is no real grade separation (a
    bridge deck with CLEAR headroom, or a road crossing under a bridge: see check_clearance). Those
    are cliffs inside the drivable area. rep.level_cliffs counts points (1 m along the road)."""
    index = R.SegmentIndex(roads, bridges=True)
    dw = R._drawn_all(roads)
    u = np.linspace(-0.95, 0.95, 9)
    for ri, r in enumerate(roads):
        if r.z is None or r.tunnel or len(r.pts) < 2 or not dw[ri].any():
            continue
        n = len(r.pts)
        hwp = r.hw + (r.flare if r.flare is not None and len(r.flare) == n else np.zeros(n))
        pidx = np.flatnonzero(dw[ri])
        for w0 in range(0, len(pidx), 48):
            sel = pidx[w0:w0 + 48]
            offs = u[None, :] * hwp[sel, None]
            if r.cut is not None and len(r.cut) == n:
                offs = np.clip(offs, r.cut[sel, 0, None] + 0.1, r.cut[sel, 1, None] - 0.1)
            _, rows, oj, marg, zo, par = R._level_samples(roads, index, dw, ri, sel, offs, cut=True)
            if not len(rows):
                continue
            dz = zo - r.cross_z(sel, offs).ravel()[rows]
            upb = np.where(dz > 0, np.array([roads[k].bridge for k in oj], bool), r.bridge)
            head = np.abs(dz) - np.where(upb, R.DECK, 0.0)
            # real grade separations: a deck with headroom (or a road crossing under a deck: check_clearance),
            # or one road crossing another CLEAR or more above it (an untagged passage)
            sep = (upb & ((head >= R.CLEAR - 0.1) | (par < R.CROSSING))) | ((par < R.CROSSING) & (np.abs(dz) >= R.CLEAR))
            bad = (marg > 0.05) & (np.abs(dz) >= R.LEVEL_MIN + 0.1) & ~sep
            rep.level_cliffs += len(np.unique(rows[bad] // offs.shape[1]))
            for row, i_ in zip(*np.unique(rows[bad] // offs.shape[1], return_index=True)):
                _spot(rep, "cliff", r.pts[sel[row]], r, dz[bad][i_])


def check_clearance(roads, rep: Report):
    """Headroom under every bridge deck over each carriageway crossing under it (roads.deck_headroom):
    rep.low_clearance = crossings (runs along the deck) below roads.CLEAR - 5 cm, rep.min_headroom the
    smallest headroom over any crossing road."""
    index = R.SegmentIndex(roads, bridges=True)
    dw = R._drawn_all(roads)
    for bi, b in enumerate(roads):
        if not b.bridge or b.tunnel or b.z is None or len(b.pts) < 2 or not dw[bi].any():
            continue
        h = R.deck_headroom(roads, index, bi, dw)
        if not np.isfinite(h).any():
            continue
        lo = float(np.nanmin(h))
        rep.min_headroom = lo if rep.min_headroom is None else min(rep.min_headroom, lo)
        rep.low_clearance += len(R._runs(np.isfinite(h) & (h < R.CLEAR - 0.05)))


def check_cover(roads, index, rep: Report):
    """The outer edge lines of a road are its border: no vertex of a less important road (surface,
    rounded corner or skirt, exactly as the meshes are written) may lie on top of it within them.
    roads.section/_capped lay everything there under the other surface; this counts what is left."""
    for name, r, mesh in R.ribbons(roads, index=index):
        ri = int(name.split("_")[0])
        if r.bridge:
            continue
        for part in mesh.parts.values():
            p = np.asarray(part.positions)
            skip = None
            if r.cut is not None and np.isfinite(r.cut).any():       # (a wall parts the two there)
                near = np.concatenate([np.linalg.norm(q[:, None] - r.pts[None], axis=2).argmin(axis=1)
                                       for q in np.array_split(p[:, :2], len(p) // 4000 + 1)])
                skip = R._parted(r, near, 1)
            zo = R.owner_surface(roads, index, ri, p[:, :2], margin=0.0, skip=skip)
            dz = p[:, 2] - zo
            over = ~np.isnan(zo) & (dz > 1e-3) & (dz < R.WARP_MAX)
            rep.covered += int(over.sum())
            for k in np.flatnonzero(over):
                _spot(rep, "covered", p[k], r, dz[k])


def main_roads(roads):
    """Indices of the roads nothing may ever lie on: the route, every road with markings, roundabouts
    and every bridge deck (not tunnels: the hill above a tunnel is real). Bridges of small roads are
    in too: terrain stood up to 3.5 m over a service bridge in a test town (nothing else clears them)."""
    return [ri for ri, r in enumerate(roads)
            if r.z is not None and not r.tunnel and len(r.pts) > 1 and (r.on_route or r.marked or r.ring or r.bridge)
            and (r.keep is None or r.keep.any())]


def clear_main_roads(roads, positions, margin, gap, cell=16.0, level=None):
    """Push every vertex (positions: (n, 3) array, changed in place) that lies within `margin` of the
    carriageway of a main road (negative: that far inside its edges) down to `gap` under the road
    surface. The hard guarantee behind "nothing on the main road": terrain, paving, verges ... can
    only ever be under it. Returns the number of vertices moved."""
    P = positions
    if not len(P):
        return 0
    zcap = _zcap(roads, P[:, :2], margin, gap, cell)
    over = P[:, 2] > zcap
    if level is not None:
        over &= P[:, 2] < zcap + level
    P[over, 2] = zcap[over]
    return int(over.sum())


def drivable(roads):
    """Every road with a built surface (not tunnels): for things that must not stand in ANY
    carriageway, side streets included (house steps and shutters on village lanes)."""
    return [ri for ri, r in enumerate(roads)
            if r.z is not None and not r.tunnel and len(r.pts) > 1 and (r.keep is None or r.keep.any())]


def _zcap(roads, xy, margin, gap, cell=16.0, which=None):
    """Highest allowed height at each point: `gap` under the surface of a main road (or of the roads
    `which`) whose carriageway (+ margin) covers it, inf elsewhere."""
    P = xy
    zcap = np.full(len(P), np.inf)
    if not len(P):
        return zcap
    keys = np.floor(P[:, :2] / cell).astype(np.int64)
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    ks = keys[order]
    starts = np.r_[0, np.flatnonzero((np.diff(ks, axis=0) != 0).any(axis=1)) + 1]
    bucket = {tuple(ks[s]): order[s:e] for s, e in zip(starts, np.r_[starts[1:], len(order)])}
    box_lo, box_hi = P[:, :2].min(axis=0), P[:, :2].max(axis=0)
    for ri in (main_roads(roads) if which is None else which):
        r = roads[ri]
        shown = R.drawn(r) if not r.bridge else np.ones(len(r.pts), bool)
        fl = r.flare if r.flare is not None else np.zeros(len(r.pts))
        a, b = r.pts[:-1], r.pts[1:]
        pad = r.hw + np.maximum(fl[:-1], fl[1:]) + max(margin, 0.0)
        near = ((np.minimum(a, b) - pad[:, None] <= box_hi).all(axis=1)
                & (np.maximum(a, b) + pad[:, None] >= box_lo).all(axis=1) & shown[:-1] & shown[1:])
        for si in np.flatnonzero(near):
            reach = r.hw + max(fl[si], fl[si + 1]) + max(margin, 0.0)
            lo = np.minimum(r.pts[si], r.pts[si + 1]) - reach
            hi = np.maximum(r.pts[si], r.pts[si + 1]) + reach
            idx = [bucket.get((cx, cy)) for cx in range(int(lo[0] // cell), int(hi[0] // cell) + 1)
                   for cy in range(int(lo[1] // cell), int(hi[1] // cell) + 1)]
            idx = [a for a in idx if a is not None]
            if not idx:
                continue
            idx = np.concatenate(idx)
            t, dist, off = R._project(P[idx, :2], r.pts[si], r.pts[si + 1])
            hw = r.hw + fl[si] * (1 - t) + fl[si + 1] * t
            on = dist < hw + margin
            if on.any():
                z = r.surface_z(si, t[on], off[on]) - gap
                zcap[idx[on]] = np.minimum(zcap[idx[on]], z)
    return zcap


def over_lane(roads, P, which, near=1.5) -> np.ndarray:
    """Which points lie on a carriageway of the roads `which` or of a way through a house (at most `near` m above or
    below its surface)."""
    P = np.asarray(P, float).reshape(-1, 3)
    out = np.zeros(len(P), bool)
    through = [ri for ri, r in enumerate(roads) if getattr(r, "passage", None) is not None and r.z is not None]
    for group in (list(which), through):
        z = _zcap(roads, P, 0.1, 0.0, which=group) if group else np.full(len(P), np.inf)
        ok = np.isfinite(z)
        out[ok] |= np.abs(P[ok, 2] - z[ok]) < near
    return out


EDGE_SAMPLES = np.arange(1, 8) / 8.0


def clear_edges(P, tris, cap, rounds=4) -> int:
    """Triangles, not only vertices, stay under the caps: a terrain triangle from a lowered vertex
    on the road to a high bank vertex beside it still crossed the road edge (up to 1 m above the
    carriageway). Every mesh edge is sampled; where a sample lies above cap(xy) the endpoint that
    weighs most there is lowered just enough. Returns the number of vertices lowered."""
    if not len(tris):
        return 0
    tris = np.asarray(tris).reshape(-1, 3)
    e = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    a, b = e[:, 0], e[:, 1]
    s = EDGE_SAMPLES
    xy = P[a, None, :2] + s[None, :, None] * (P[b, None, :2] - P[a, None, :2])
    c = cap(xy.reshape(-1, 2)).reshape(len(e), len(s))
    hit = np.isfinite(c).any(axis=1)
    a, b, c = a[hit], b[hit], c[hit]
    moved = np.zeros(len(P), bool)
    for _ in range(rounds):
        z = P[a, 2, None] + s[None, :] * (P[b, 2, None] - P[a, 2, None])
        over = z - c
        k, m = np.nonzero(over > 1e-4)
        if not len(k):
            break
        w = s[m]
        lower_b = w >= 0.5
        v = np.where(lower_b, b[k], a[k])
        dz = over[k, m] / np.where(lower_b, w, 1 - w)
        need = np.zeros(len(P))
        np.maximum.at(need, v, dz)
        P[:, 2] -= need
        moved |= need > 0
    return int(moved.sum())


class PaveCap:
    """Lowest paving height on a 0.5 m raster (blocks of 64 m), eroded by one cell so the blended
    rim is left alone, minus gap: the terrain must stay under paving (it showed through as light
    aerial-photo patches and flickered where both lay within 2 cm). Picklable plain data."""
    RES, BLOCK = 0.5, 128
    PART = 4_000_000        # samples at a time (a whole city at once took several GB)

    def __init__(self, mesh, gap):
        self.gap = gap
        self.blocks = {}
        for part in mesh.parts.values():
            if part.indices:
                p = np.asarray(part.positions, float)
                self._add(p[np.asarray(part.indices, int).reshape(-1, 3)])
        for Z in self.blocks.values():
            ok = np.isfinite(Z)
            e = ok.copy()
            e[1:] &= ok[:-1]; e[:-1] &= ok[1:]; e[:, 1:] &= ok[:, :-1]; e[:, :-1] &= ok[:, 1:]
            Z[~e] = np.inf

    def _add(self, T):
        res, n = self.RES, self.BLOCK
        edge = np.max(np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2), axis=1)
        kk = np.clip(np.ceil(edge / (res * 0.5)).astype(int), 1, 60)
        for k in np.unique(kk):
            g = np.arange(k + 1)
            u, v = np.meshgrid(g, g)
            m = u + v <= k
            u, v = u[m] / k, v[m] / k
            whole = T[kk == k]
            step = max(1, self.PART // len(u))
            for s in range(0, len(whole), step):
                self._samples(whole[s:s + step], u, v, res, n)

    def _samples(self, t, u, v, res, n):
        Q = ((1 - u - v)[None, :, None] * t[:, None, 0] + u[None, :, None] * t[:, None, 1]
             + v[None, :, None] * t[:, None, 2]).reshape(-1, 3)
        ci = np.floor(Q[:, :2] / res).astype(np.int64)
        # lowest sample per cell: sort by cell, minimum z of every run
        cid = (ci[:, 0] + (1 << 30)) * (1 << 31) + (ci[:, 1] + (1 << 30))
        order = np.argsort(cid)
        cid = cid[order]
        first = np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]])
        cells, z = ci[order[first]], np.minimum.reduceat(Q[order, 2], first)
        # then block by block (cells sorted by block so every block is one slice)
        bk = np.floor_divide(cells, n)
        bid = (bk[:, 0] + (1 << 30)) * (1 << 31) + (bk[:, 1] + (1 << 30))
        o2 = np.argsort(bid, kind="stable")
        bid, cells, z, bk = bid[o2], cells[o2], z[o2], bk[o2]
        cuts = np.flatnonzero(np.r_[True, bid[1:] != bid[:-1], True])
        for a, b in zip(cuts[:-1], cuts[1:]):
            key = (int(bk[a, 0]), int(bk[a, 1]))
            Z = self.blocks.setdefault(key, np.full((n, n), np.inf))
            lc = cells[a:b] - np.array(key) * n
            Z[lc[:, 1], lc[:, 0]] = np.minimum(Z[lc[:, 1], lc[:, 0]], z[a:b])

    def __call__(self, xy):
        out = np.full(len(xy), np.inf)
        if not self.blocks or not len(xy):
            return out
        ci = np.floor(xy / self.RES).astype(np.int64)
        bk = np.floor_divide(ci, self.BLOCK)
        for key in map(tuple, np.unique(bk, axis=0)):
            Z = self.blocks.get(key)
            if Z is None:
                continue
            sel = np.flatnonzero((bk[:, 0] == key[0]) & (bk[:, 1] == key[1]))
            lc = ci[sel] - np.array(key) * self.BLOCK
            out[sel] = Z[lc[:, 1], lc[:, 0]] - self.gap
        return out


HOLLOW_R = 3.0       # m: ground with paving this near in HOLLOW_DIRS of 8 directions is a gap in the paving
HOLLOW_DIRS = 6


def hollow_cap(pave, xy):
    """Height that ground in a narrow gap of the paving may have: the highest paving around it (spikes of earth
    stood up at the end of a retaining wall, between the square above and the one below). inf elsewhere."""
    out = np.full(len(xy), np.inf)
    k = np.flatnonzero(~np.isfinite(pave(xy)))
    seen, top = np.zeros(len(k), int), np.full(len(k), -np.inf)
    for t in np.arange(8) * np.pi / 4:
        near = np.full(len(k), np.nan)
        for r in np.arange(HOLLOW_R, 0.4, -0.5):                # (the nearest one is written last)
            z = pave(xy[k] + r * np.array([np.cos(t), np.sin(t)]))
            near = np.where(np.isfinite(z), z, near)
        hit = np.isfinite(near)
        seen += hit
        top = np.where(hit, np.maximum(top, np.where(hit, near, 0.0)), top)
    ok = seen >= HOLLOW_DIRS
    out[k[ok]] = top[ok]
    return out


HIDE_MAX = 1.5       # m: paving at most this far above the ground hides it (not a deck over a street)
_g = [(i, j) for i in range(8) for j in range(8 - i)]
HIDE_AT = np.array([(i / 7, j / 7, 1 - (i + j) / 7) for i, j in _g])       # sample points on a triangle
HIDE_BORDER = 1.5    # m along the tile borders where the ground stays (paving of two tiles may not meet exactly)


def hide_covered(tiles, mesh) -> tuple:
    """Terrain triangles wholly under paving are not exported (`tile.shown`): nobody sees them, they cost
    memory, shadows and collision work. Only well inside one paved surface: around its rim, at gaps and at
    tile borders the ground stays. Returns (triangles left out, all triangles)."""
    from .. import native
    cap = PaveCap(mesh, gap=0.0)
    # The cap is a 0.5 m raster that also fills cells the paving only touches: slits of up to 11 m2 between
    # paving and a wall or road lost their ground and one looked (and drove) through the world.
    exact = None
    if native.lib is not None:
        T3 = [np.asarray(p.positions, float)[np.asarray(p.indices, int).reshape(-1, 3)] for p in mesh.parts.values()
              if len(p.indices)]
        exact = native.Bvh(np.concatenate(T3)) if T3 else None
    gone = total = 0
    for t in tiles:
        I = np.asarray(t.indices, np.int64).reshape(-1, 3)
        total += len(I)
        t.shown = None
        if not len(I):
            continue
        P = np.asarray(t.positions, float)
        lo, hi = P[:, :2].min(axis=0) + HIDE_BORDER, P[:, :2].max(axis=0) - HIDE_BORDER
        h = cap(P[:, :2]) - P[:, 2]
        ok = (h > 0) & (h < HIDE_MAX) & (P[:, :2] > lo).all(axis=1) & (P[:, :2] < hi).all(axis=1)
        cand = np.flatnonzero(ok[I].all(axis=1))
        if not len(cand):
            continue
        T = P[I[cand]]
        good = np.ones(len(cand), bool)
        if exact is not None:          # (rays up from a dense grid on each triangle, its rim included)
            q = np.einsum("sv,tvk->stk", HIDE_AT, T).reshape(-1, 3)
            _, hit, _ = exact.cast(q - [0, 0, 0.02], (0, 0, 1), HIDE_MAX + 0.02, any_hit=True)
            good &= (hit.reshape(len(HIDE_AT), -1) >= 0).all(axis=0)
        for w in ((.5, .5, 0), (0, .5, .5), (.5, 0, .5), (1 / 3, 1 / 3, 1 / 3), (.67, .17, .16), (.17, .67, .16), (.17, .16, .67)):
            q = np.tensordot(np.array(w), T, axes=(0, 1))
            d = cap(q[:, :2]) - q[:, 2]
            good &= (d > 0) & (d < HIDE_MAX)
        keep = np.ones(len(I), bool)
        keep[cand[good]] = False
        gone += int(good.sum())
        t.shown = I[keep]
    return gone, total


def cut_mesh(mesh, roads, margin, offset=(0.0, 0.0), prefix="", headroom=4.0, which=None) -> int:
    """Drop the triangles of parts named prefix* that reach into the carriageway (+ margin) of a main
    road (or of the roads `which`) below headroom above it (house steps, doors, shutters that stuck
    1 m into the road). Returns the number of triangles dropped."""
    cut = 0
    for mat, part in list(mesh.parts.items()):
        if not mat.startswith(prefix) or not part.indices:
            continue
        P = np.asarray(part.positions, float)
        zc = _zcap(roads, P[:, :2] + np.asarray(offset), margin, 0.0, which=which)
        bad = np.isfinite(zc) & (P[:, 2] < zc + headroom)
        if not bad.any():
            continue
        tri = np.asarray(part.indices, int).reshape(-1, 3)
        keep = ~bad[tri].any(axis=1)
        cut += int((~keep).sum())
        part.indices = [tuple(t) for t in tri[keep]]
        if not part.indices:
            del mesh.parts[mat]          # (an empty mesh makes AC log "Mesh ... is empty")
    return cut


# -- no solid wall in a carriageway ----------------------------------------------------------------
WALL_INSET = 0.25    # m inside the carriageway edge (incl. junction rounding / island room) that must be free
WALL_LOW = 0.10      # m above the road surface from which a solid counts (lower: kerb foot, foundation)
WALL_HEAD = 4.0      # m: higher parts are over the road (bridge, passage roof, a house above a tunnel)
WALL_SAMPLE = 0.4    # m between the test points on a triangle
WALL_CUT_EDGE = 0.15  # offending triangles are split down to this edge length, then the hits are dropped
# collision materials of the roadside mesh (export/assetto.py names them 1WALL_*); the map-edge blocks
# (barriers.edge_closures, also irl_concrete) are built into their own mesh and never checked
WALL_ROADSIDE = ("rs_rail", "bw_wall", "bw_hedge", "irl_concrete", "fs_pump")


def wall_roads(roads):
    """Every built carriageway a car drives on: ground roads, bridge decks and tunnels (each one is
    compared at its own height, so a wall under a bridge or a house above a tunnel is fine)."""
    return [ri for ri, r in enumerate(roads)
            if r.z is not None and len(r.pts) > 1 and (r.keep is None or r.keep.any())]


class Carriageways:
    """The drawn segments of the roads `which` (default wall_roads) in a bucket grid, for "is this point
    inside a carriageway, between WALL_LOW and WALL_HEAD above its surface" tests. Width = half width +
    junction rounding (flare, which also holds the island room) - inset; no round cap beyond a ribbon's
    end (ribbons stop there)."""
    CELL = 8.0

    def __init__(self, roads, which=None, inset=WALL_INSET):
        self.roads = roads
        rows = []
        for ri in (wall_roads(roads) if which is None else which):
            r = roads[ri]
            if r.z is None or len(r.pts) < 2:
                continue
            shown = R.driven(r)          # (pieces on a square count: the paving is the road there)
            seg = np.flatnonzero(shown[:-1] & shown[1:])
            if not len(seg):
                continue
            n = len(r.pts)
            fl = r.flare if r.flare is not None and len(r.flare) == n else np.zeros(n)
            first = (seg == 0) | ~shown[np.maximum(seg - 1, 0)]
            last = (seg + 2 >= n) | ~shown[np.minimum(seg + 2, n - 1)]
            ins = inset.get(ri, WALL_INSET) if isinstance(inset, dict) else inset
            h = r.hw + fl - ins
            hl = hr = h
            if getattr(r, "cut", None) is not None and len(r.cut) == n:
                # a level cut (roads side by side at two heights): the ribbon ends at the cut on that side
                # (both sides narrowed: a retaining wall stayed in the lane at a tunnel fork in Bern)
                hl, hr = np.minimum(h, r.cut[:, 1] - ins), np.minimum(h, -r.cut[:, 0] - ins)
                h = np.maximum(hl, hr)
            rows.append((np.full(len(seg), ri), seg, r.pts[seg], r.pts[seg + 1], h[seg],
                         h[seg + 1], first, last,
                         np.minimum(r.z[seg], r.z[seg + 1]), np.maximum(r.z[seg], r.z[seg + 1]),
                         np.column_stack([hl[seg], hl[seg + 1]]), np.column_stack([hr[seg], hr[seg + 1]])))
        if rows:
            cols = [np.concatenate(c) for c in zip(*rows)]
        else:
            cols = [np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0),
                    np.zeros(0, bool), np.zeros(0, bool), np.zeros(0), np.zeros(0), np.zeros((0, 2)), np.zeros((0, 2))]
        self.ri, self.si, self.a, self.b, self.h0, self.h1, self.first, self.last, self.zmin, self.zmax, self.hl, self.hr = cols
        reach = np.maximum(self.h0, self.h1) + 0.5           # (+ camber/bank slack for the cell z range)
        lo = np.floor((np.minimum(self.a, self.b) - reach[:, None]) / self.CELL).astype(np.int64)
        hi = np.floor((np.maximum(self.a, self.b) + reach[:, None]) / self.CELL).astype(np.int64)
        self.cells = {}
        self.zcell = {}
        for k in range(len(self.ri)):
            for cx in range(lo[k, 0], hi[k, 0] + 1):
                for cy in range(lo[k, 1], hi[k, 1] + 1):
                    self.cells.setdefault((cx, cy), []).append(k)
        for key, ks in self.cells.items():
            ks = np.asarray(ks)
            self.cells[key] = ks
            self.zcell[key] = (float(self.zmin[ks].min()) - 1.0, float(self.zmax[ks].max()) + 1.0)

    def __bool__(self):
        return bool(len(self.ri))

    def hits(self, xy, zlo, zhi=None, want_road=False):
        """Per point: does a carriageway cover xy (n, 2) whose surface z_r has zlo < z_r + WALL_HEAD and
        zhi > z_r + WALL_LOW (zhi defaults to zlo: a point; a vertical span tests a whole wall height).
        want_road: also the index of a road hit (-1 none)."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        zlo = np.broadcast_to(np.asarray(zlo, float), (len(xy),))
        zhi = zlo if zhi is None else np.broadcast_to(np.asarray(zhi, float), (len(xy),))
        hit = np.zeros(len(xy), bool)
        road = np.full(len(xy), -1)
        if not len(xy) or not self:
            return (hit, road) if want_road else hit
        pairs = self._pairs(xy, zlo, zhi)
        if pairs is None:
            return (hit, road) if want_road else hit
        P, R_, zr = pairs
        h = (zlo[P] < zr + WALL_HEAD) & (zhi[P] > zr + WALL_LOW)
        hit[P[h]] = True
        road[P[h]] = R_[h]
        return (hit, road) if want_road else hit

    def surface_above(self, xy, zmin):
        """Per point: the lowest carriageway surface over xy that lies above zmin (inf: none)."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        zmin = np.broadcast_to(np.asarray(zmin, float), (len(xy),))
        out = np.full(len(xy), np.inf)
        pairs = self._pairs(xy, zmin - WALL_HEAD, np.full(len(xy), np.inf)) if len(xy) and self else None
        if pairs is not None:
            P, _, zr = pairs
            m = zr > zmin[P]
            np.minimum.at(out, P[m], zr[m])
        return out

    def _pairs(self, xy, zlo, zhi):
        """(point, road, surface z) of every carriageway covering a point (cells pre-filtered by height)."""
        keys = np.floor(xy / self.CELL).astype(np.int64)
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        ks = keys[order]
        starts = np.r_[0, np.flatnonzero((np.diff(ks, axis=0) != 0).any(axis=1)) + 1]
        P_, S_, T_, O_ = [], [], [], []
        for s0, s1 in zip(starts, np.r_[starts[1:], len(order)]):
            key = (int(ks[s0, 0]), int(ks[s0, 1]))
            segs = self.cells.get(key)
            if segs is None:
                continue
            pi = order[s0:s1]
            zl, zh = self.zcell[key]
            pi = pi[(zlo[pi] < zh + WALL_HEAD) & (zhi[pi] > zl + WALL_LOW)]
            if not len(pi):
                continue
            a, b = self.a[segs], self.b[segs]
            d = b - a
            dd = np.maximum((d * d).sum(axis=1), 1e-12)
            px, py = xy[pi, 0:1], xy[pi, 1:2]
            traw = ((px - a[:, 0]) * d[:, 0] + (py - a[:, 1]) * d[:, 1]) / dd
            t = np.clip(traw, 0.0, 1.0)
            qx, qy = a[:, 0] + t * d[:, 0], a[:, 1] + t * d[:, 1]
            dist = np.hypot(px - qx, py - qy)
            off = ((py - qy) * d[:, 0] - (px - qx) * d[:, 1]) / np.sqrt(dd)
            hl, hr = self.hl[segs], self.hr[segs]
            hw = np.where(off >= 0, hl[:, 0] + t * (hl[:, 1] - hl[:, 0]), hr[:, 0] + t * (hr[:, 1] - hr[:, 0]))
            # beyond a segment's end only into the wedge of a bend (<= 1 m), never past a ribbon's end
            over = np.abs(traw - t) * np.sqrt(dd)
            on = ((dist < hw) & (over <= 1.0)
                  & ~((traw < 0) & self.first[segs]) & ~((traw > 1) & self.last[segs]))
            i, j = np.nonzero(on)
            if not len(i):
                continue
            P_.append(pi[i])
            S_.append(segs[j])
            T_.append(t[i, j])
            O_.append(off[i, j])
        if not P_:
            return None
        P, S, T, O = map(np.concatenate, (P_, S_, T_, O_))
        R_ = self.ri[S]
        zr = np.empty(len(P))
        for ri in np.unique(R_):
            m = R_ == ri
            zr[m] = self.roads[ri].surface_z(self.si[S[m]], T[m], O[m])
        return P, R_, zr

    def _dense(self):
        """zcell as two dense arrays (lowest / highest road height per cell, +-inf where none)."""
        if getattr(self, "_grid", None) is None:
            keys = np.array(list(self.zcell.keys()), np.int64).reshape(-1, 2)
            k0 = keys.min(axis=0) if len(keys) else np.zeros(2, np.int64)
            shape = tuple((keys.max(axis=0) - k0 + 1) if len(keys) else (1, 1))
            ZL, ZH = np.full(shape, np.inf), np.full(shape, -np.inf)
            for (cx, cy), (zl, zh) in self.zcell.items():
                ZL[cx - k0[0], cy - k0[1]], ZH[cx - k0[0], cy - k0[1]] = zl, zh
            self._grid = (k0, ZL, ZH)
        return self._grid

    def near(self, lo, hi, zlo, zhi):
        """Triangles (bounding boxes lo/hi (n, 2), height ranges zlo/zhi) that may reach a carriageway."""
        out = np.zeros(len(lo), bool)
        if not self or not len(lo):
            return out
        k0, ZL, ZH = self._dense()
        c0 = np.floor(lo / self.CELL).astype(np.int64) - k0
        c1 = np.floor(hi / self.CELL).astype(np.int64) - k0
        span = c1 - c0
        small = span.max(axis=1) <= 3
        for k in np.flatnonzero(~small):            # (big roofs, long walls: few)
            x0, y0 = max(int(c0[k, 0]), 0), max(int(c0[k, 1]), 0)
            x1, y1 = min(int(c1[k, 0]) + 1, ZL.shape[0]), min(int(c1[k, 1]) + 1, ZL.shape[1])
            if x0 < x1 and y0 < y1:
                out[k] = bool(((zhi[k] > ZL[x0:x1, y0:y1] + WALL_LOW) & (zlo[k] < ZH[x0:x1, y0:y1] + WALL_HEAD)).any())
        for dx in range(4):
            for dy in range(4):
                m = small & (span[:, 0] >= dx) & (span[:, 1] >= dy) & ~out
                if not m.any():
                    continue
                cx, cy = c0[m, 0] + dx, c0[m, 1] + dy
                ok = (cx >= 0) & (cy >= 0) & (cx < ZL.shape[0]) & (cy < ZL.shape[1])
                zl, zh = np.full(len(cx), np.inf), np.full(len(cx), -np.inf)
                zl[ok], zh[ok] = ZL[cx[ok], cy[ok]], ZH[cx[ok], cy[ok]]
                idx = np.flatnonzero(m)
                out[idx[(zhi[idx] > zl + WALL_LOW) & (zlo[idx] < zh + WALL_HEAD)]] = True
        return out


def _tri_samples(T, spacing=WALL_SAMPLE, kmax=80):
    """Points on triangles T (n, 3, 3): a barycentric grid with about `spacing` between points.
    Returns (points (m, 3), triangle of each point (m,))."""
    if not len(T):
        return np.zeros((0, 3)), np.zeros(0, int)
    edge = np.max(np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2), axis=1)
    kk = np.clip(np.ceil(edge / spacing).astype(int), 1, kmax)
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


def _tri_hits(cw, T, whole=False):
    """Per triangle (n, 3, 3): does any part of it stand in a carriageway (Carriageways.hits)?
    whole=True: also per triangle whether ALL its test points do (then it can go without splitting)."""
    out = np.zeros(len(T), bool)
    full = np.zeros(len(T), bool)
    if not len(T):
        return (out, full) if whole else out
    cand = np.flatnonzero(cw.near(T[:, :, :2].min(axis=1), T[:, :, :2].max(axis=1),
                                  T[:, :, 2].min(axis=1), T[:, :, 2].max(axis=1)))
    for c0 in range(0, len(cand), 4000):            # (memory: big wall triangles give many samples)
        sub = cand[c0:c0 + 4000]
        pts, own = _tri_samples(T[sub])
        h = cw.hits(pts[:, :2], pts[:, 2])
        out[sub[np.unique(own[h])]] = True
        if whole:
            miss = np.zeros(len(T), bool)
            miss[sub[np.unique(own[~h])]] = True
            full[sub] = out[sub] & ~miss[sub]
    return (out, full) if whole else out


def _split4(P, N, U):
    """Each triangle (P, N, U: (n, 3, k)) into four by its edge midpoints."""
    def mids(A):
        return (A[:, [0, 1, 2]] + A[:, [1, 2, 0]]) / 2      # m01, m12, m20
    out = []
    for A in (P, N, U):
        m = mids(A)
        c = [np.stack([A[:, 0], m[:, 0], m[:, 2]], axis=1), np.stack([m[:, 0], A[:, 1], m[:, 1]], axis=1),
             np.stack([m[:, 2], m[:, 1], A[:, 2]], axis=1), np.stack([m[:, 0], m[:, 1], m[:, 2]], axis=1)]
        out.append(np.concatenate(c))
    n = out[1]
    out[1] = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
    return out


def cut_out_walls(part, cw, offset=(0.0, 0.0), edge=WALL_CUT_EDGE, depth=9):
    """Drop what stands in a carriageway from a Part: offending triangles are split (normals and UVs
    interpolated) down to `edge` and only the pieces in the carriageway are dropped, so a wall keeps
    everything beside the road. Returns (triangles found in a carriageway, triangles dropped)."""
    if not part.indices:
        return 0, 0
    P = np.asarray(part.positions, float)
    off = np.array([offset[0], offset[1], 0.0])
    tri = np.asarray(part.indices, int).reshape(-1, 3)
    bad, full = _tri_hits(cw, P[tri] + off, whole=True)
    if not bad.any():
        return 0, 0
    found = int(bad.sum())
    N = np.asarray(part.normals, float)
    U = np.asarray(part.uvs, float)
    part_ = bad & ~full
    TP, TN, TU = P[tri[part_]], N[tri[part_]], U[tri[part_]]
    keep = [tri[~bad]]
    newP, newN, newU = [], [], []
    dropped = int(full.sum())
    for _ in range(depth):
        if not len(TP):
            break
        big = np.max(np.linalg.norm(TP - np.roll(TP, 1, axis=1), axis=2), axis=1) > edge
        dropped += int((~big).sum())             # small enough: the hit pieces go
        TP, TN, TU = TP[big], TN[big], TU[big]
        if not len(TP):
            break
        TP, TN, TU = _split4(TP, TN, TU)
        h, full = _tri_hits(cw, TP + off, whole=True)
        newP.append(TP[~h]), newN.append(TN[~h]), newU.append(TU[~h])
        dropped += int(full.sum())               # wholly in the carriageway: no need to split it further
        h &= ~full
        TP, TN, TU = TP[h], TN[h], TU[h]
    dropped += len(TP)
    base = len(P)
    pos, nrm, uvs = list(part.positions), list(part.normals), list(part.uvs)
    idx = [tuple(map(int, t)) for t in np.concatenate(keep)]
    for A, B, C in zip(newP, newN, newU):
        for k in range(len(A)):
            pos += [tuple(map(float, v)) for v in A[k]]
            nrm += [tuple(map(float, v)) for v in B[k]]
            uvs += [tuple(map(float, v)) for v in C[k]]
            idx.append((base, base + 1, base + 2))
            base += 3
    part.positions, part.normals, part.uvs, part.indices = pos, nrm, uvs, idx
    return found, dropped


DECK_EDGE = 0.9     # m beyond a deck's footway that houses keep clear of (parapet + railing)


def deck_widths(roads):
    """{road index: negative inset} of every drawn bridge deck: the carriageway widened by its widest
    footway (Road.walks) and DECK_EDGE, for the "no house on a deck" test."""
    out = {}
    for ri, r in enumerate(roads):
        if not r.bridge or r.tunnel or r.z is None or len(r.pts) < 2:
            continue
        walks = getattr(r, "walks", None) or {}
        out[ri] = -(max(walks.values(), default=0.0) + DECK_EDGE)
    return out


def _wall_parts(meshes, details=False):
    """(mesh, material, part, offset, kind) of every collision part: meshes = [(mesh, offset, kind)];
    kind 'buildings' / 'bridges': all but facade details (irl_d_*, unless details), 'roadside': WALL_ROADSIDE."""
    for mesh, off, kind in meshes:
        if mesh is None:
            continue
        for mat, part in list(mesh.parts.items()):
            solid = mat in WALL_ROADSIDE if kind == "roadside" else (details or not mat.startswith("irl_d_"))
            if solid and part.indices:
                yield mesh, mat, part, off, kind


def count_walls(meshes, roads, cw=None) -> int:
    """Collision triangles standing in a carriageway (see Carriageways), without changing anything."""
    cw = cw or Carriageways(roads)
    n = 0
    for _, _, part, off, _ in _wall_parts(meshes):
        P = np.asarray(part.positions, float) + np.array([off[0], off[1], 0.0])
        n += int(_tri_hits(cw, P[np.asarray(part.indices, int).reshape(-1, 3)]).sum())
    return n


def walls_in_roads(meshes, roads, rep: Report, log=print, cut=True) -> int:
    """Hard rule "no solid wall in a carriageway" on the collision meshes as built (houses, bridge and
    tunnel structures, walls / hedges / guard rails / retaining walls / pumps of the roadside mesh):
    counts the triangles inside the carriageway of any drivable road (bridges and tunnels at their own
    level) between WALL_LOW and WALL_HEAD above its surface, and as the last resort cuts them out
    (cut_out_walls). rep.walls_found / walls_cut / walls_left. Returns walls_found."""
    cw = Carriageways(roads)
    found = {}
    for mesh, mat, part, off, kind in _wall_parts(meshes):
        if cut:
            f, d = cut_out_walls(part, cw, off)
            rep.walls_cut += d
            if not part.indices:
                del mesh.parts[mat]              # (an empty mesh makes AC log "Mesh ... is empty")
        else:
            P = np.asarray(part.positions, float) + np.array([off[0], off[1], 0.0])
            f = int(_tri_hits(cw, P[np.asarray(part.indices, int).reshape(-1, 3)]).sum())
        if f:
            k = f"{kind}:{mat}" if kind == "roadside" else kind
            found[k] = found.get(k, 0) + f
    # houses never reach onto a bridge deck: its whole width counts there (footways + parapet, no inset),
    # the facade details too (a roof of the house beside the Kornhausbruecke stood 3 m over its footway)
    decks = deck_widths(roads)
    if decks:
        dw = Carriageways(roads, which=list(decks), inset=decks)
        houses = [(m, off, "buildings") for m, off, k in meshes if k == "buildings"]
        for mesh, mat, part, off, kind in _wall_parts(houses, details=True):
            if cut:
                f, d = cut_out_walls(part, dw, off)
                rep.walls_cut += d
                if not part.indices:
                    del mesh.parts[mat]
            else:
                P = np.asarray(part.positions, float) + np.array([off[0], off[1], 0.0])
                f = int(_tri_hits(dw, P[np.asarray(part.indices, int).reshape(-1, 3)]).sum())
            if f:
                found["houses on decks"] = found.get("houses on decks", 0) + f
    rep.walls_found += sum(found.values())
    rep.walls_left = count_walls(meshes, roads, cw) if cut else rep.walls_found
    if found:
        what = ", ".join(f"{k} {v}" for k, v in sorted(found.items(), key=lambda kv: -kv[1]))
        rep.notes.append(f"walls in carriageways: {what}")
        log(f"Walls in carriageways: {rep.walls_found} collision triangles ({what})"
            + (f", cut out ({rep.walls_cut} pieces dropped), {rep.walls_left} left" if cut else ""))
    else:
        log("Walls in carriageways: none")
    return rep.walls_found


EVERY_MAX = 1.0      # ground further above a side street belongs to another level


def _clear_job(shared, item):
    roads, margin, gap, pave, every = shared
    which = drivable(roads) if every else None
    positions, tris = item
    P = np.array(positions, float)
    n = clear_main_roads(roads, P, margin, gap)
    if pave is not None:
        zc = pave(P[:, :2])
        over = P[:, 2] > zc
        P[over, 2] = zc[over]
        n += int(over.sum())
        zc = hollow_cap(pave, P[:, :2])
        over = P[:, 2] > zc
        P[over, 2] = zc[over]
        n += int(over.sum())
    if every:
        zc = _zcap(roads, P[:, :2], 0.0, gap, which=which)
        over = (P[:, 2] > zc) & (P[:, 2] < zc + EVERY_MAX)
        P[over, 2] = zc[over]
        n += int(over.sum())

    def cap(xy):
        c = _zcap(roads, xy, 0.0, gap)
        if every:
            c = np.minimum(c, _zcap(roads, xy, 0.0, gap, which=which))
        return c if pave is None else np.minimum(c, pave(xy))
    n += clear_edges(P, tris, cap)
    return P, n


LOD_MID, LOD_FAR = 4.0, 8.0


def _lod_job(shared, tile):
    from .terrain import lod_of
    roads, pave = shared if isinstance(shared, tuple) else (shared, None)
    every = drivable(roads)
    out = []

    def cap(xy):
        # every built road (side streets too) and the paving: the coarse 4 m / 8 m grids spanned road
        # cuts and covered up to 14000 m2 of streets and squares by up to 1.9 m from afar
        c = np.minimum(_zcap(roads, xy, 0.0, 0.15), _zcap(roads, xy, 0.0, 0.15, which=every))
        return c if pave is None else np.minimum(c, pave(xy))
    for step in (LOD_MID, LOD_FAR):
        P, N, U, idx, top = lod_of(tile, step)                 # (skirt vertices from top on)
        clear_main_roads(roads, P[:top], 0.4, 0.15)
        zc = cap(P[:top, :2])
        over = P[:top, 2] > zc
        P[:top][over, 2] = zc[over]
        grid = idx[np.all(idx < top, axis=1)]
        clear_edges(P, grid, cap)
        out.append((P, N, U, idx))
    return out


def lod_tiles(tiles, roads, pave=None):
    """Middle and far levels of every finished tile (after all clearing), roads and paving kept clear."""
    for t, (mid, far) in zip(tiles, parallel.pmap_shared(_lod_job, (roads, pave), tiles)):
        t.mid, t.lod = mid, far


def clear_tiles(tiles, roads, margin, gap, pave=None, every=False) -> int:
    """clear_main_roads (+ mesh edges, + under paving when given) for all terrain tiles, on all
    cores; tile border vertices are then lowered together (no cracks). every: under side streets too
    (ground stood up to 30 cm above their asphalt where several streets meet on a ramp)."""
    moved = 0
    jobs = [(t.positions, t.indices) for t in tiles]
    for t, (P, n) in zip(tiles, parallel.pmap_shared(_clear_job, (roads, margin, gap, pave, every), jobs)):
        t.positions = P
        moved += n
    _join_borders(tiles)
    return moved


DRAWN_MAX = 0.6      # m: ground this far above a built carriageway is a leftover, more is another level
DRAWN_AT = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5], [.5, 0, .5],
                     [.75, .25, 0], [.25, .75, 0], [0, .75, .25], [0, .25, .75], [.75, 0, .25], [.25, 0, .75],
                     [1 / 3, 1 / 3, 1 / 3]])


def clear_drawn(tiles, T, gap=0.03, rounds=3) -> int:
    """Ground lying a little above a carriageway as it is BUILT (T: triangles) goes under it. A side road
    laid onto a more important one is lower than its own profile there, so the rules on profiles
    (clear_tiles) left up to 30 cm of ground on the asphalt. Returns the number of vertices lowered."""
    from .. import native
    if native.lib is None or not len(T):
        return 0
    moved = 0
    for t in tiles:
        P = np.array(t.positions, float)
        I = np.asarray(t.indices, np.int64).reshape(-1, 3)
        if not len(I):
            continue
        lo, hi = P[:, :2].min(axis=0), P[:, :2].max(axis=0)
        near = T[(T[:, :, :2].max(axis=1) >= lo).all(axis=1) & (T[:, :, :2].min(axis=1) <= hi).all(axis=1)]
        if not len(near):
            continue
        bvh, low = native.Bvh(near), np.zeros(len(P), bool)
        for _ in range(rounds):
            q = np.einsum("sv,tvk->stk", DRAWN_AT, P[I])
            d, hit, _ = bvh.cast(q.reshape(-1, 3), (0, 0, -1), DRAWN_MAX)
            s, k = np.nonzero((hit >= 0).reshape(q.shape[:2]))
            if not len(k):
                break
            need = np.zeros(len(P))
            np.maximum.at(need, I[k][DRAWN_AT[s] > 0], np.repeat(d.reshape(q.shape[:2])[s, k] + gap, (DRAWN_AT[s] > 0).sum(axis=1)))
            P[:, 2] -= need
            low |= need > 0
        if low.any():
            t.positions = P
            moved += int(low.sum())
    if moved:
        _join_borders(tiles)
    return moved


def _join_borders(tiles):
    """Vertices on tile borders take the lowest height of all tiles that share them (no cracks)."""
    grids, _ = _tile_sampler(tiles)
    border = []
    low = {}
    for key, (t, z) in grids.items():
        n = z.shape[0]
        for rr in range(n):
            for cc in ((0, n - 1) if 0 < rr < n - 1 else range(n)):
                k = (round((key[0] * TILE + cc * t.res) * 100), round((key[1] * TILE + rr * t.res) * 100))
                low[k] = min(low.get(k, np.inf), z[rr, cc])
                border.append((z, rr, cc, k))
    for z, rr, cc, k in border:
        z[rr, cc] = low[k]
    _resnap_edges(grids)
    for t, z in grids.values():
        t.positions[:, 2] = z.ravel()


FLAT_KIT = ("sw_", "rs_verge", "rl_", "rs_walk")     # flat things: this far above a road = another level
OTHER_LEVEL = 1.5


def clear_mesh(mesh, roads, margin, gap, skip=()) -> int:
    """clear_main_roads for every part of an engine-neutral Mesh (positions are lists of tuples).
    Flat kit (footways, kerbs, verges, track beds) more than OTHER_LEVEL above the road stays: it belongs
    to a bridge or bank over it (footways of the Hardbruecke hung as 7 m curtains down to the street)."""
    moved = 0
    for mat, part in mesh.parts.items():
        if mat in skip or not part.positions:
            continue
        P = np.asarray(part.positions, float)
        n = clear_main_roads(roads, P, margin, gap, level=OTHER_LEVEL if mat.startswith(FLAT_KIT) else None)
        if n:
            part.positions = [tuple(v) for v in P]
            moved += n
    return moved


def check_route(route, roads, index, rep: Report):
    if route is None or len(route) < 2:
        return
    covered = np.zeros(len(route), bool)
    bridges = [r for r in roads if r.bridge]   # bridges are not in the segment index
    for k, p in enumerate(route):
        cand = index.near(p[0] - 1, p[1] - 1, p[0] + 1, p[1] + 1)
        cand += [(roads.index(b), si) for b in bridges for si in range(len(b.pts) - 1)
                 if np.abs(b.pts[si] - p).max() < 30]
        for ri, si in cand:
            r = roads[ri]
            if not (r.keep[si] or r.keep[si + 1]):
                continue
            _, dist, _ = R._project(p[None, :], r.pts[si], r.pts[si + 1])
            if dist[0] <= r.hw + 0.3:
                covered[k] = True
                break
    step = np.linalg.norm(np.diff(route, axis=0), axis=1).mean()
    run = 0.0
    for c in covered:
        run = 0.0 if c else run + step
        if run >= GAP and run - step < GAP:
            rep.route_gaps += 1


def summary(rep: Report) -> str:
    parts = [f"{rep.km:.1f} km checked",
             *([f"{rep.cleared} points pushed under main roads"] if rep.cleared else []),
             f"{rep.kinks_found} bumps smoothed" if rep.kinks_found else "no bumps",
             f"steepest {rep.max_grade * 100:.0f} %"]
    if rep.ground_fixed:
        parts.append(f"{rep.ground_fixed} ground points lowered")
    problems = []
    if rep.kinks_left:
        problems.append(f"{rep.kinks_left} bumps left")
    if rep.ground_left:
        problems.append(f"ground above road at {rep.ground_left} points")
    if rep.junction_steps:
        problems.append(f"{rep.junction_steps} junction steps")
    if rep.overlap_steps:
        problems.append(f"{rep.overlap_steps} points where a road lies on top of another")
    if rep.level_cliffs:
        problems.append(f"{rep.level_cliffs} points where a road lies 1 m or more over another without a wall")
    if rep.low_clearance:
        problems.append(f"{rep.low_clearance} crossings under a bridge with less than {R.CLEAR:.1f} m headroom "
                        f"(lowest {rep.min_headroom:.1f} m)")
    if rep.covered:
        problems.append(f"{rep.covered} points of a side road above a more important road")
    if rep.route_gaps:
        problems.append(f"{rep.route_gaps} gaps along the route")
    return "Road check: " + ", ".join(parts) + (" — " + "; ".join(problems) if problems else " — all good")
