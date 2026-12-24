"""AI line (ai/fast_lane.ai) along the route of a road track.

Without it AC reports TRACK LENGTH 0: no track progress, no AI cars, no ideal line. The format is
version 7 as written by Kunos' own tracks (checked against the installed ones):

    int version=7, int count, int lapTime=0, int sampleCount=0
    count x (float x, y, z (AC axes), float length, int id)
    int count, count x 18 floats: speed, gas, brake, obsoleteLatG, radius, sideLeft, sideRight,
        camber, direction, normal xyz, length, forward xyz, tag, grade
    int hasGrid  (Kunos files carry a lookup grid; 0 = none, AC builds what it needs itself)
"""

from __future__ import annotations

import struct

import numpy as np

from ..scene import roads as R

STEP = 1.5          # m between AI points (Kunos tracks: about 1.4 m)
# The ideal line is for the player's sports car, not for traffic (that has lanes of its own): AC colours it by the
# gas and brake stored in it. It used to follow the legal limit, with 30 % gas wherever the limit was reached: yellow
# straights and green hairpins (user feedback, mountain road test).
LAT_G = 8.5         # m/s2 in corners (a road sports car on dry asphalt)
BRAKE = 7.5         # m/s2 braking for a corner
ACCEL, V_FULL = 3.0, 78.0   # m/s2 pulling away briskly, not flat out (else a third of the line is red); fades to 0 towards V_FULL
V_TOP = 42.0        # m/s
# AC knows three colours only (IdealLine in acs.exe, sampled every 5 m): brake > 0.1 red, else gas > 0.9 green, else
# orange. Wanted: orange before every corner and in slight bends as well (2026-12-24):
HARD_BRAKE = 3.5    # m/s2: from here on red; gentler slowing down is orange
WARN_T, WARN_MIN = 1.6, 30.0    # orange this long (s) / far (m) ahead of a red stretch or a bend
BEND = 0.35         # share of the cornering grip from which a bend is orange ...
V_BEND = 36.0       # ... at the speed of the line, or at this speed (m/s) where the line is faster
RED_MIN, ORANGE_MIN, GREEN_MIN = 10.0, 15.0, 35.0       # m: shorter stretches take the colour around them
AFTER_RED = 20.0    # m of orange behind every red stretch: through the corner one braked for
KEEP_RIGHT = 0.5    # on two-way roads the line runs this share of the right half from the centre
EDGE_MARGIN = 1.1   # the ideal (racing) line stays this far inside the drawn edges
LIFT = 0.05         # line above the asphalt as drawn: AC draws the ideal line at the spline height
                    # (on the surface it vanished into the road wherever the mesh was a bit higher)
# traffic lanes (ai/traffic_fwd.ai, ai/traffic_rev.ai + data/irlmap_lanes.json for the traffic app)
SAME_LEVEL = 1.5           # m: a drawn surface further off is the bridge above (NaN: none)
CUT_ROOM = 0.35           # m: beside the line where two levels part stand a wall and its nose
CAR_EDGE = 1.15           # m a traffic car's centre keeps from the carriageway edge
LANE_OFF = (1.2, 1.9)   # lane centre right of the road axis: half the half width, within these bounds
LANE_LAT_G = 2.6        # m/s2 in corners: everyday driving, well below the racing line's 4.5
LANE_STEP = 4.0         # m between the points the traffic app reads
STOP_REACH = 4.5        # m: a stop/give-way line belongs to a lane passing this close in its direction


def _resample(route, step):
    seg = np.hypot(*np.diff(route, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    n = max(2, int(s[-1] // step) + 1)
    at = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(at, s, route[:, 0]), np.interp(at, s, route[:, 1])]), at


def _pairs(roads, only=None):
    """(road, segment) pairs of the roads a line runs on: the given Road pieces (city lap) or the route."""
    ids = None if only is None else {id(r) for r in only}
    return [(ri, si) for ri, r in enumerate(roads) if r.z is not None
            and (r.on_route if ids is None else id(r) in ids) for si in range(len(r.pts) - 1)]


def _surface(roads, pts, only=None):
    """(z, left edge distance, right edge distance, legal speed km/h) of the route road under each point."""
    pairs = _pairs(roads, only)
    if not pairs:
        pairs = [(ri, si) for ri, r in enumerate(roads) if r.z is not None for si in range(len(r.pts) - 1)]
    segs = R._Segs(roads, pairs)
    lo_s, hi_s = np.minimum(segs.a, segs.b), np.maximum(segs.a, segs.b)
    z = np.full(len(pts), np.nan)
    left, right = np.full(len(pts), 3.0), np.full(len(pts), 3.0)
    limit = np.full(len(pts), 50.0)
    lims = {}
    for c0 in range(0, len(pts), 96):
        p = pts[c0:c0 + 96]
        lo, hi = p.min(axis=0) - 25, p.max(axis=0) + 25
        near = np.flatnonzero((hi_s[:, 0] >= lo[0]) & (lo_s[:, 0] <= hi[0]) & (hi_s[:, 1] >= lo[1]) & (lo_s[:, 1] <= hi[1]))
        if not len(near):
            continue
        t, dist, off = R._project_many(p, segs.a[near], segs.b[near])
        k = dist.argmin(axis=1)
        for j in range(len(p)):
            ri, si = pairs[near[k[j]]]
            r = roads[ri]
            tt, oo = float(t[j, k[j]]), float(off[j, k[j]])
            z[c0 + j] = float(r.surface_z(si, tt, oo))
            hw = r.hw + (0.0 if r.flare is None else r.flare[si] * (1 - tt) + r.flare[si + 1] * tt)
            left[c0 + j], right[c0 + j] = max(0.5, hw - oo), max(0.5, hw + oo)
            if r.cut is not None and len(r.cut) == len(r.pts):
                # (another level begins at the cut: the carriageway ends there, the line may have to come back)
                left[c0 + j] = min(left[c0 + j], max(float(r.cut[si, 1]) - CUT_ROOM - oo, -2.0))
                right[c0 + j] = min(right[c0 + j], max(oo - float(r.cut[si, 0]) - CUT_ROOM, -2.0))
            if ri not in lims:
                lims[ri] = R.speed_limit(r)
            limit[c0 + j] = lims[ri][min(si + (tt > 0.5), len(r.pts) - 1)]
    if np.isnan(z).all():
        return None
    ok = ~np.isnan(z)
    z = np.interp(np.arange(len(z)), np.flatnonzero(ok), z[ok])
    return z, left, right, limit


def _lane_offset(roads, pts, only=None):
    """Signed offset (m, positive = right) of the driving line from the route centreline: Switzerland
    drives on the right, so on two-way roads the line sits in the middle of the right lane, on one-way
    roads with several lanes in the right-hand lane. Smoothed so lane changes at junctions are gentle."""
    pairs = _pairs(roads, only)
    if not pairs:
        return np.zeros(len(pts))
    segs = R._Segs(roads, pairs)
    off = np.zeros(len(pts))
    for c0 in range(0, len(pts), 256):
        p = pts[c0:c0 + 256]
        t, dist, _ = R._project_many(p, segs.a, segs.b)
        k = dist.argmin(axis=1)
        for j in range(len(p)):
            r = roads[pairs[k[j]][0]]
            if r.ring:
                off[c0 + j] = 0.0
            elif not r.oneway:
                # (around a traffic island the carriageway is wider: keep to the middle of the lane)
                isl = 0.0 if r.island is None else float(r.island[pairs[k[j]][1]])
                off[c0 + j] = KEEP_RIGHT * r.hw + isl * 0.6
            elif r.lanes >= 2:
                off[c0 + j] = r.hw - r.hw / r.lanes
    w = 21
    return np.convolve(np.pad(off, w // 2, mode="edge"), np.ones(w) / w, mode="valid")


def island_bounds(roads, xy, clear=1.0):
    """Per route point the smallest offset (m, positive = right) that keeps the line right of a
    traffic island in the road (roads.island_room/isle_axis) by `clear`, -inf where there is none:
    the racing line may use both lanes but never runs through an island or its hatched area."""
    from ..scene import roads as R
    lo = np.full(len(xy), -np.inf)
    d = np.gradient(xy, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    rn = np.column_stack([d[:, 1], -d[:, 0]])
    for r in roads:
        for isle in getattr(r, "isles", None) or []:
            s, ax, left, h, lines = R.isle_axis(r, isle)
            for k in range(len(ax)):
                near = np.flatnonzero(np.linalg.norm(xy - ax[k], axis=1) < lines[k] + 4.0)
                for i in near:
                    off = float(np.dot(ax[k] - xy[i], rn[i]))
                    lo[i] = max(lo[i], off + max(lines[k], h[k]) + clear)
    return lo


def racing_offset(xy, left, right, margin=EDGE_MARGIN, ends=20, lo_min=None):
    """Signed offset (m, positive = right) of an ideal line from the polyline xy that may use the whole
    carriageway (both lanes of a two-way road) between left/right edge distances: an elastic band
    pulled straight at several scales and kept `margin` inside the edges. The first and last `ends`
    points stay on the centre (start and finish)."""
    n = len(xy)
    d = np.gradient(xy, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    rn = np.column_stack([d[:, 1], -d[:, 0]])
    lo, hi = -(left - margin), right - margin
    if lo_min is not None:
        lo = np.maximum(lo, np.minimum(lo_min, hi))
    bad = lo > hi
    lo[bad] = hi[bad] = 0.5 * (right[bad] - left[bad])
    fix = np.zeros(n, bool)
    fix[:ends], fix[-ends:] = True, True
    o = np.zeros(n)
    for k in (48, 24, 12, 6, 3, 1):
        if n <= 2 * k:
            continue
        for _ in range(ROUNDS):
            p = xy + rn * o[:, None]
            q = p.copy()
            # least bending (a line pulled straight is the shortest way: it hugs the inside of a corner all the
            # way round and turns tightly at both ends; least bending goes outside - apex - outside)
            q[k:-k] = 0.5 * (p[:-2 * k] + p[2 * k:])
            if n > 4 * k:
                q[2 * k:-2 * k] = (4.0 * (p[k:-3 * k] + p[3 * k:-k]) - p[:-4 * k] - p[4 * k:]) / 6.0
            o = o + 0.6 * np.einsum("ij,ij->i", q - p, rn)
            o = np.clip(o, lo, hi)
            o[fix] = 0.0
    w = 9
    o = np.convolve(np.pad(o, w // 2, mode="edge"), np.ones(w) / w, mode="valid")
    return np.clip(o, lo, hi)


ROUNDS = 150


def pace(s, radius):
    """(speed m/s, gas, brake) along a line for a sports car: as fast as corners allow, braking late but in
    time, full gas on straights."""
    n = len(s)
    ds = np.diff(s)
    corner = np.sqrt(LAT_G * radius)
    v = np.minimum(V_TOP, corner)
    v[0] = 0.0
    for i in range(n - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * BRAKE * ds[i]))
    for i in range(1, n):
        a = ACCEL * max(1.0 - v[i - 1] / V_FULL, 0.02)
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * a * ds[i - 1]))
    acc = np.gradient(v ** 2, np.maximum(s, np.arange(n) * 1e-6)) / 2.0
    acc = np.convolve(np.pad(acc, 3, mode="edge"), np.ones(7) / 7, mode="valid")
    c = colours(s, v, radius, acc)
    brake = np.where(c == RED, np.clip(-acc / BRAKE, 0.2, 1.0), 0.0)
    gas = np.where(c == GREEN, 1.0, np.where(c == ORANGE, 0.5, 0.0))
    return v, gas, brake


GREEN, ORANGE, RED = 0, 1, 2


def _runs(c):
    """[(first, last + 1, value)] of the stretches of one colour."""
    k = np.r_[0, np.flatnonzero(np.diff(c)) + 1, len(c)]
    return [(int(a), int(b), int(c[a])) for a, b in zip(k[:-1], k[1:])]


def _merge_short(c, s, colour, least, into):
    """Stretches of `colour` shorter than `least` m become `into` (not at the two ends)."""
    for a, b, v in _runs(c):
        if v == colour and a > 0 and b < len(c) and s[b] - s[a] < least:
            c[a:b] = into


def colours(s, v, radius, acc):
    """Colour of the ideal line per point: red where the car has to brake hard, orange in bends (slight ones too),
    where it slows down gently and on the way to every red stretch or bend, green elsewhere."""
    grip = np.minimum(v, V_BEND) ** 2 / radius / LAT_G
    c = np.where(acc < -HARD_BRAKE, RED, np.where((grip > BEND) | (acc < -0.8), ORANGE, GREEN))
    _merge_short(c, s, RED, RED_MIN, ORANGE)
    for a, b, col in _runs(c):
        if col == RED:
            k = int(np.searchsorted(s, s[b - 1] + AFTER_RED))
            c[b:k] = np.maximum(c[b:k], ORANGE)
    _merge_short(c, s, ORANGE, ORANGE_MIN, GREEN)
    out = c.copy()
    for a, _, col in _runs(c):
        if col == GREEN or a == 0:
            continue
        far = max(WARN_MIN, WARN_T * v[a])
        k = int(np.searchsorted(s, s[a] - far))
        out[k:a] = np.maximum(out[k:a], ORANGE)
    _merge_short(out, s, GREEN, GREEN_MIN, ORANGE)
    return out


class Obstacles:
    """What a car keeps off sideways: raised kerbs, footways, islands and walls beside its line."""
    REACH, STEP = 2.4, 0.1
    CAR = 1.15            # half a car and a hand
    SHIFT = 1.2           # most a line moves
    TILT = 0.25           # cross slope no wheel should run on

    def __init__(self, road, kerbs, walls):
        from .. import native
        self.b = None
        if native.lib is None:
            return
        sets = [(np.concatenate(k), f) for k, f in ((road, 1), (kerbs, 2), (walls, 4)) if len(k) and sum(map(len, k))]
        T = np.concatenate([k for k, _ in sets])
        self.o = np.r_[T[:, 0, :2].mean(axis=0), 0.0]
        self.b = native.Bvh(T - self.o, np.concatenate([np.full(len(k), f, np.uint8) for k, f in sets]))

    def blocked(self, xy, z, left):
        """(points, offsets to the left): is there something raised or solid?"""
        off = np.arange(-self.REACH, self.REACH + 1e-6, self.STEP)
        n, m = len(xy), len(off)
        q = np.column_stack([(xy[:, None] + left[:, None] * off[None, :, None]).reshape(-1, 2), np.repeat(z + 0.6, m)]) - self.o
        tk, ik, _ = self.b.cast(q, (0, 0, -1), 1.6, want=2)
        tr, ir, _ = self.b.cast(q, (0, 0, -1), 1.6, want=1)
        out = ((ik >= 0) & ((ir < 0) | (tr - tk > 0.03))).reshape(n, m)
        # asphalt falling away sideways (one road bent down to another beside it, the nose of a level wall)
        h = np.where(ir >= 0, -tr, np.nan).reshape(n, m)
        tilt = np.abs(h[:, 4:] - h[:, :-4])            # (over 0.4 m)
        out[:, 2:-2] |= np.nan_to_num(tilt, nan=0.0) > self.TILT * 4 * self.STEP
        solid = np.zeros((n, m), bool)
        for up in (0.4, 0.9, 1.6, 2.6, 3.5):           # (a storey reaching out over the lane counts as well)
            o = np.column_stack([xy, z + up]) - self.o
            for sg in (1.0, -1.0):
                t, i, _ = self.b.cast(o, np.column_stack([left * sg, np.zeros(n)]), self.REACH, want=4)
                solid |= (i >= 0)[:, None] & (sg * off[None] >= t[:, None])
        return off, out, solid

    def shift(self, xy, z, closed=False):
        """Sideways move (to the left, m) that keeps a car on this line clear, eased along it."""
        n = len(xy)
        if self.b is None or n < 20:
            return np.zeros(n)
        d = np.gradient(xy, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        off, B, W = self.blocked(xy, z, np.column_stack([-d[:, 1], d[:, 0]]))
        B, W = (q | np.roll(q, 1, axis=0) | np.roll(q, -1, axis=0) for q in (B, W))      # (a car's length)
        B = B + 6.0 * W                       # (between a wall and a kerb: over the kerb)
        cand = np.arange(-self.SHIFT, self.SHIFT + 1e-6, self.STEP)
        cand = cand[np.argsort(np.abs(cand), kind="stable")]
        hit = np.stack([(B * (np.abs(off - c) <= self.CAR)).sum(axis=1) for c in cand], axis=1)
        best = cand[hit.argmin(axis=1)]                # (the smallest move among the freest)
        w = 5
        mode = "wrap" if closed else "edge"
        win = np.lib.stride_tricks.sliding_window_view(np.pad(best, w, mode=mode), 2 * w + 1)
        big = win[np.arange(n), np.abs(win).argmax(axis=1)]
        big = np.where((win.max(axis=1) > 0.05) & (win.min(axis=1) < -0.05), best, big)      # (narrow both ways)
        return np.convolve(np.pad(big, w, mode=mode), np.ones(2 * w + 1) / (2 * w + 1), "valid")


def _off_cuts(left, right, keep=CAR_EDGE, most=1.6):
    """Move to the left (m) that keeps a car off the carriageway's end on either side, eased along the line."""
    need = np.where(left + right < 2 * keep, 0.5 * (left - right), np.maximum(keep - right, 0.0) - np.maximum(keep - left, 0.0))
    need = np.clip(need, -most, most)
    w = 6
    win = np.lib.stride_tricks.sliding_window_view(np.pad(need, w, mode="edge"), 2 * w + 1)
    big = win[np.arange(len(need)), np.abs(win).argmax(axis=1)]
    return np.convolve(np.pad(big, w, mode="edge"), np.ones(2 * w + 1) / (2 * w + 1), "valid")


def _keep_clear(free, xy, z, closed=False):
    """The line moved off kerbs and walls (twice: the first move changes what is beside it)."""
    if free is None:
        return xy
    for _ in range(2):
        sh = free.shift(xy, z, closed)
        if np.abs(sh).max() < 0.02:
            break
        d = np.gradient(xy, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        xy = xy + np.column_stack([-d[:, 1], d[:, 0]]) * sh[:, None]
        if closed:
            xy[-1] = xy[0]
    return xy


def build(roads, route, surface=None, only=None, free=None) -> bytes | None:
    """fast_lane.ai for the route (local x east, y north), or None without a route. surface: a
    signage.DrawnSurface of the road meshes as written (the line lies LIFT above them)."""
    if route is None or len(route) < 2:
        return None
    xy, s = _resample(np.asarray(route, float)[:, :2], STEP)
    # the carriageway around the route centreline, then the ideal line inside it (both lanes)
    surf = _surface(roads, xy, only)
    if surf is None:
        return None
    d0 = np.gradient(xy, axis=0)
    d0 /= np.maximum(np.linalg.norm(d0, axis=1, keepdims=True), 1e-9)
    right_n = np.column_stack([d0[:, 1], -d0[:, 0]])
    xy = xy + right_n * racing_offset(xy, surf[1], surf[2], lo_min=island_bounds(roads, xy))[:, None]
    surf = _surface(roads, xy, only)
    if surf is not None:
        xy = _keep_clear(free, xy, _one_level(surf[0]) if only is not None else surf[0])
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    surf = _surface(roads, xy, only)
    if surf is None:
        return None
    z, left, right, limit = surf
    if only is not None:
        z = _one_level(z)            # (one point up on the bridge the lap also crosses: 7 m spike, Zuerich)
    if surface is not None:
        zd = surface.height(xy, near=z)
        z = np.where(np.abs(zd - z) < SAME_LEVEL, np.maximum(zd, z - 0.3), z)
    z = z + LIFT
    return along(np.column_stack([xy, z]), left, right)


def along(p3, left, right) -> bytes:
    """The ai file for finished line points (n, 3; local x, y, z up) and the room beside them: direction, bends,
    grade, speed and colours."""
    p3 = np.asarray(p3, float)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p3[:, :2], axis=0).T))]
    ac = np.column_stack([p3[:, 0], p3[:, 2], -p3[:, 1]]).astype(np.float32)     # AC: x, y up, z south

    # direction, curvature (radius) and grade
    d = np.gradient(p3, s, axis=0)
    fwd2 = d[:, :2] / np.maximum(np.linalg.norm(d[:, :2], axis=1, keepdims=True), 1e-9)
    heading = np.unwrap(np.arctan2(fwd2[:, 1], fwd2[:, 0]))
    k = np.gradient(heading, s)
    k = np.convolve(k, np.ones(9) / 9, mode="same")          # (OSM corners are polylines)
    radius = 1.0 / np.maximum(np.abs(k), 1e-4)
    grade = d[:, 2]
    fwd = np.column_stack([fwd2[:, 0], grade, -fwd2[:, 1]])
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)

    v, gas, brake = pace(s, radius)
    return _encode(ac, s, v, gas, brake, radius, left, right, k, fwd, grade)


def _encode(ac, s, v, gas, brake, radius, left, right, k, fwd, grade) -> bytes:
    n = len(s)
    out = bytearray(struct.pack("<4i", 7, n, 0, 0))
    for i in range(n):
        out += struct.pack("<4fi", ac[i, 0], ac[i, 1], ac[i, 2], s[i], i)
    out += struct.pack("<i", n)
    mid = np.r_[(s[:-1] + s[1:]) / 2, s[-1]]
    for i in range(n):
        out += struct.pack("<18f", v[i], gas[i], brake[i], 0.0, min(radius[i], 9999.0), left[i], right[i],
                           0.0, float(np.sign(k[i]) or 1.0), 0.0, 1.0, 0.0, mid[i],
                           fwd[i, 0], fwd[i, 1], fwd[i, 2], 0.0, grade[i])
    out += struct.pack("<i", 0)
    return bytes(out)


def _one_level(z, reach=20, tol=0.9):
    """Heights along a closed line without jumps onto a neighbouring street at another level (a ramp beside
    the street it leaves): points far off the median of the stretch around them are bridged."""
    n = len(z)
    w = np.lib.stride_tricks.sliding_window_view(np.concatenate([z[-reach - 1:-1], z, z[1:reach + 1]]), 2 * reach + 1)
    bad = np.abs(z - np.median(w, axis=1)) > tol
    bad |= np.r_[bad[1:], False] | np.r_[False, bad[:-1]]
    if not bad.any() or bad.all():
        return z
    k = np.flatnonzero(~bad)
    return np.interp(np.arange(n), k, z[k], period=None)


def _traffic_offset(roads, pts, only=None):
    """Offset (m, right of the travel direction) of the traffic lane centre: middle of the right lane on
    two-way roads (and on roundabouts, so cars of both lanes pass each other), the right-hand lane of a
    multi-lane one-way road, the middle of a single-lane one-way road. Smoothed over ~30 m."""
    pairs = _pairs(roads, only)
    if not pairs:
        return np.full(len(pts), LANE_OFF[0]), np.zeros(len(pts), bool)
    segs = R._Segs(roads, pairs)
    off = np.zeros(len(pts))
    oneway = np.zeros(len(pts), bool)
    for c0 in range(0, len(pts), 256):
        p = pts[c0:c0 + 256]
        t, dist, _ = R._project_many(p, segs.a, segs.b)
        k = dist.argmin(axis=1)
        for j in range(len(p)):
            ri, si = pairs[k[j]]
            r = roads[ri]
            if r.oneway and not r.ring:
                oneway[c0 + j] = True
                off[c0 + j] = (r.hw - r.hw / r.lanes) if r.lanes >= 2 else 0.0
            else:
                isl = 0.0 if r.island is None else float(r.island[si])
                # (never closer than the car's own half width to the edge: in a 3.5 m village lane the cars
                # of both directions brushed along the houses, Netstal)
                off[c0 + j] = min(float(np.clip(0.5 * r.hw, *LANE_OFF)), max(r.hw - CAR_EDGE, 0.0)) + isl * 0.6
    w = 21
    return np.convolve(np.pad(off, w // 2, mode="edge"), np.ones(w) / w, mode="valid"), oneway


def _project_stops(xy, stops):
    """(index, kind, extra) of every stop line (x, y, dx, dy, kind, ...) that lies across this lane in
    its travel direction, sorted along the lane."""
    if not stops or len(xy) < 2:
        return []
    d = np.gradient(xy, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    out = []
    for st in stops:
        p, dd = np.array(st[:2], float), np.array(st[2:4], float)
        dist = np.linalg.norm(xy - p, axis=1)
        i = int(dist.argmin())
        if dist[i] <= STOP_REACH and float(d[i] @ dd) > 0.6:
            out.append((i, st[4], list(st[5:])))
    out.sort(key=lambda x: x[0])
    return out


def traffic_lanes(roads, route, surface=None, traffic=None, loops=None, free=None):
    """Traffic lanes for both directions of the route: [(name, ai bytes, lane dict)], empty without a
    route. The lane dict is what the in-game traffic app reads (data/irlmap_lanes.json): AC points every
    LANE_STEP m, the speed (km/h) a calm driver would go there (legal limit, corners, braking ahead) and
    the stop lines (traffic lights by junction/group, stop and give-way lines) along it. The reverse lane
    is left out where most of the route is one-way."""
    if not loops and (route is None or len(route) < 2):
        return []
    traffic = traffic or {}
    stops = [list(s[:4]) + ["signal"] + list(s[4:6]) for s in traffic.get("stops", [])] + \
            [list(s) for s in traffic.get("yields", [])]
    if loops:       # city laps: closed, each in its own driving direction
        lines = [(f"loop{k + 1}", np.asarray(q.xy, float), q.roads) for k, q in enumerate(loops)]
    else:
        base = np.asarray(route, float)[:, :2]
        lines = [("fwd", base, None), ("rev", base[::-1].copy(), None)]
    out = []
    for name, line, only in lines:
        xy, _ = _resample(line, STEP)
        off, oneway = _traffic_offset(roads, xy, only)
        if name == "rev" and oneway.mean() > 0.2:
            continue
        d0 = np.gradient(xy, axis=0)
        d0 /= np.maximum(np.linalg.norm(d0, axis=1, keepdims=True), 1e-9)
        xy = xy + np.column_stack([d0[:, 1], -d0[:, 0]]) * off[:, None]
        if only is not None:
            from ..scene.citylap import _closed_smooth
            xy = _closed_smooth(xy[:-1], 3.0, STEP)      # (street corners: a curve a car can drive)
            xy = np.vstack([xy, xy[:1]])
        surf = _surface(roads, xy, only)
        if surf is not None:              # (off the line where a level ends beside it)
            mv = _off_cuts(surf[1], surf[2])
            if np.abs(mv).max() > 0.02:
                d1 = np.gradient(xy, axis=0)
                d1 /= np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), 1e-9)
                xy = xy + np.column_stack([-d1[:, 1], d1[:, 0]]) * mv[:, None]
                if only is not None:
                    xy[-1] = xy[0]
                surf = _surface(roads, xy, only)
        if surf is not None and free is not None:
            xy = _keep_clear(free, xy, _one_level(surf[0]) if only is not None else surf[0], only is not None)
            surf = _surface(roads, xy, only)
        if surf is None:
            continue
        z, l0, r0, limit = surf
        if only is not None:
            z = _one_level(z)
        hw = 0.5 * (l0 + r0)
        left, right = np.maximum(hw + off, 0.5), np.maximum(hw - off, 0.5)
        if surface is not None:
            zd = surface.height(xy, near=z)
            z = np.where(np.abs(zd - z) < SAME_LEVEL, np.maximum(zd, z - 0.3), z)
        z = z + LIFT
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        p3 = np.column_stack([xy, z])
        ac = np.column_stack([p3[:, 0], p3[:, 2], -p3[:, 1]]).astype(np.float32)
        d = np.gradient(p3, s, axis=0)
        fwd2 = d[:, :2] / np.maximum(np.linalg.norm(d[:, :2], axis=1, keepdims=True), 1e-9)
        k = np.gradient(np.unwrap(np.arctan2(fwd2[:, 1], fwd2[:, 0])), s)
        k = np.convolve(k, np.ones(9) / 9, mode="same")
        radius = 1.0 / np.maximum(np.abs(k), 1e-4)
        grade = d[:, 2]
        fwd = np.column_stack([fwd2[:, 0], grade, -fwd2[:, 1]])
        fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
        n = len(xy)
        v = np.minimum(limit / 3.6, np.sqrt(LANE_LAT_G * radius))
        for _ in range(2 if only is not None else 1):         # (a loop: once more round, over the joint)
            for i in range(n - 2, -1, -1):                    # brake gently ahead of corners
                v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * 2.0 * (s[i + 1] - s[i])))
            if only is not None:
                v[-1] = min(v[-1], v[0])
        gas = np.full(n, 0.6)
        brake = np.zeros(n)
        ai = _encode(ac, s, v, gas, brake, radius, left, right, k, fwd, grade)
        # what the app reads: every LANE_STEP m
        every = max(1, int(round(LANE_STEP / STEP)))
        idx = np.arange(0, n, every)
        st = [{"i": int(i // every), "kind": kind, "j": extra[0] if extra else None,
               "g": extra[1] if len(extra) > 1 else None} for i, kind, extra in _project_stops(xy, stops)]
        lane = {"name": name, "file": f"traffic_{name}.ai", "step": float(s[idx[1]] - s[idx[0]]) if len(idx) > 1 else LANE_STEP,
                "p": [round(float(c), 2) for c in ac[idx].ravel()],
                "v": [round(float(x) * 3.6, 1) for x in v[idx]],
                "stops": st}
        if only is not None:
            lane["loop"] = True
            if idx[-1] != n - 1:                 # close it: the last point is the first again
                lane["p"] += lane["p"][:3]
                lane["v"].append(lane["v"][0])
        out.append((name, ai, lane))
    return out
