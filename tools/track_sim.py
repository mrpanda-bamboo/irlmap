"""Virtual test drive over a finished track: no game, no graphics card, about half a minute per track.

A car with four wheels follows EVERY traffic lane and the lap / route at its legal speed. Checked every 25 cm:
  hole      a wheel (or a point of the lane's width) has no surface under it
  step      a wheel jumps more than STEP against the slope around it
  jolt      vertical acceleration at the lane's speed above JOLT g (the car would lift off or bottom out)
  wall      something solid inside the car's outline
  thing     something visible but not solid inside the outline (sign, tree, rail ...)
  low       less than HEAD m of headroom
  hanging   asphalt, footway or track bed standing upright between two levels
Then a car is put down at random places on all roads and squares: every wheel must find ground (spots at the
map's edge left out). Last: collision meshes too big for the game's physics (wheels sink into them).

usage: py tools/track_sim.py <track id or folder> [...] [spots=20000]
Prints the places grouped (x east, y north), writes cache/sim/<track>.json."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from trackray import DRIVE, ROAD, SEEN, WALL, Track  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "cache" / "sim"
DS = 0.25
WHEELS = np.array([[1.3, 0.76], [1.3, -0.76], [-1.3, 0.76], [-1.3, -0.76]])    # ahead, left (m)
HALF = 0.95          # half width of the outline
STEP = 0.06
JOLT = 0.6           # g (the real car's worst on a good track was 0.41)
HEAD = 3.8
FAST = 1.3           # the ideal line is checked at this share of the traffic's speed there
SIDE = 8.0           # m beside the lane that are looked at
CLOSE = 0.6             # m from a car's middle to anything upright
DROP = 2.5
MAX_TRIS = 12500     # assetto.SOLID_TRIS
PAINT = ("rs_paint", "paint_", "shadow", "rl_tram", "_rl_")      # (not "rl_": every house material is irl_...)


def lanes(track: Path):
    """(name, points (n, 3) in the local frame, speed m/s) of all lanes of a track."""
    out = []
    f = track / "data" / "irlmap_lanes.json"
    if f.exists():
        for ln in json.loads(f.read_text())["lanes"]:
            p = np.array(ln["p"], float).reshape(-1, 3)
            v = np.array(ln.get("v") or [50.0], float)
            v = np.resize(v, len(p)) if len(v) != len(p) else v
            out.append((ln["name"], np.column_stack([p[:, 0], -p[:, 2], p[:, 1]]), v / 3.6))
    f = track / "ai" / "fast_lane.ai"            # the ideal line of the lap / route (keeps right of islands)
    if f.exists():
        b = f.read_bytes()
        n = int(np.frombuffer(b, "<i4", 2)[1])
        p = np.frombuffer(b, "<f4", n * 5, 16).reshape(n, 5)[:, :3].astype(float)
        ex = np.frombuffer(b, "<f4", n * 18, 16 + n * 20 + 4).reshape(n, 18)
        v = np.clip(ex[:, 0] * 3.6, 5.0, 100.0) / 3.6      # (stored in m/s; a fast driver, not the record)
        q = np.column_stack([p[:, 0], -p[:, 2], p[:, 1]])
        if out:             # FAST times what is allowed there (a real crest throws any car at twice the limit)
            L = np.concatenate([a[:, :2] for _, a, _ in out])
            lv = np.concatenate([b for _, _, b in out])
            for a in range(0, len(q), 500):
                d = np.hypot(q[a:a + 500, None, 0] - L[None, :, 0], q[a:a + 500, None, 1] - L[None, :, 1])
                v[a:a + 500] = np.minimum(v[a:a + 500], FAST * np.where(d < 40.0, lv, 0.0).max(axis=1).clip(8.0))
        out.append(("ideal line", q, v))
    return out


def resample(p, v):
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    keep = np.r_[True, np.diff(s) > 1e-6]
    p, v, s = p[keep], v[keep], s[keep]
    q = np.arange(0.0, s[-1], DS)
    return np.column_stack([np.interp(q, s, p[:, k]) for k in range(3)]), np.interp(q, s, v)


def drive(T: Track, name, p, v, found):
    p, v = resample(p, v)
    if len(p) < 40:
        return 0.0
    k = 6                                     # heading over 3 m, as a car turns
    a, b = p[np.maximum(np.arange(len(p)) - k, 0)], p[np.minimum(np.arange(len(p)) + k, len(p) - 1)]
    d = b[:, :2] - a[:, :2]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    left = np.column_stack([-d[:, 1], d[:, 0]])

    def at(ahead, side, up=0.0):
        return np.column_stack([p[:, :2] + d * ahead + left * side, p[:, 2] + up])

    def add(kind, mask, pts, size=None, tri=None):
        for i in np.flatnonzero(mask):
            found.append((kind, float(pts[i, 0]), float(pts[i, 1]), float(size[i]) if size is not None else 0.0,
                          T.name(tri[i]) if tri is not None else "-", name))
    Z = []
    for ahead, side in WHEELS:
        q = at(ahead, side)
        z, tri = T.down(q)
        add("hole", np.isnan(z), q)
        zi = np.where(np.isnan(z), p[:, 2], z)
        Z.append(zi)
        # a step: the height change over 25 cm against the median change around it
        dz = np.diff(zi, prepend=zi[:1])
        pad = np.pad(dz, 6, mode="edge")
        med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 13), axis=1)
        add("step", np.abs(dz - med) > STEP, q, dz - med, tri)
    # the car's body: mean wheel height, 1 m window (tyre + suspension), curvature times speed squared
    m = np.mean(Z, axis=0)
    w = np.ones(5) / 5
    m = np.convolve(np.pad(m, 2, mode="edge"), w, "valid")
    h = 4
    acc = np.zeros(len(m))
    acc[h:-h] = (m[2 * h:] - 2 * m[h:-h] + m[:-2 * h]) / (h * DS) ** 2 * v[h:-h] ** 2 / 9.81
    add("jolt", np.abs(acc) > JOLT, p, acc)
    # more points across the lane: gaps narrower than a tyre track
    for side in np.arange(-1.2, 1.21, 0.2):
        q = at(0.0, side)
        z, _ = T.down(q)
        add("hole", np.isnan(z), q)
    base = m
    for up in (0.35, 0.8, 1.3):
        o = np.column_stack([p[:, :2], base + up])
        for sg in (1.0, -1.0):
            dirs = np.column_stack([left * sg, np.zeros(len(p))])
            t, i, _ = T.cast(o, dirs, HALF, WALL)
            add("wall", i >= 0, o, t, i)
            t, i, _ = T.cast(o, dirs, HALF, SEEN)
            ok = (i >= 0) & ((T.flag[np.maximum(i, 0)] & (WALL | DRIVE)) == 0)
            add("thing", ok, o, t, i)
    for side in (-0.9, 0.0, 0.9):
        o = np.column_stack([p[:, :2] + left * side, base + 1.4])
        t, i, _ = T.cast(o, (0, 0, 1), HEAD - 1.4, SEEN | WALL)
        add("low", i >= 0, o, t + 1.4, i)
    return len(p) * DS


def beside(T: Track, name, p, v, found):
    """What the driver sees beside the lane, every metre:
      track on road   a gravel surface on top of an asphalt road
      gap             no ground at all within SIDE m of the lane: one looks through into the sky
      open drop       the ground falls away (> DROP m within 3 m) to the right and nothing stands in between"""
    p, v = resample(p, v)
    p = p[::4]
    n = len(p)
    if n < 40:
        return
    a, b = p[np.maximum(np.arange(n) - 2, 0)], p[np.minimum(np.arange(n) + 2, n - 1)]
    d = b[:, :2] - a[:, :2]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    left = np.column_stack([-d[:, 1], d[:, 0]])
    ok = np.ones(n, bool)
    ok[:15] = ok[-15:] = False                       # (the map ends here)
    grav = np.array([m[0].startswith("1GRAVEL") and not m[0].startswith("1GRAVEL_b") for m in T.mesh])
    asph = np.array([m[0].startswith("1ROAD") for m in T.mesh])
    z0, tri = T.down(p)
    on = grav[T.of[np.maximum(tri, 0)]] & (tri >= 0)
    hard = asph[T.of[np.maximum(tri, 0)]] & (tri >= 0)
    near = np.convolve(hard, np.ones(41), "same") > 20          # (an asphalt road before and after)
    for i in np.flatnonzero(on & near):
        found.append(("track on road", float(p[i, 0]), float(p[i, 1]), 1.0, T.name(tri[i]), name))
    base = np.where(np.isnan(z0), p[:, 2], z0)
    offs = np.arange(-SIDE, SIDE + 0.01, 0.15)
    H = np.full((n, len(offs)), np.nan)
    for k, o in enumerate(offs):
        q = np.column_stack([p[:, :2] + left * o, base])
        H[:, k], _ = T.down(q, above=3.0, reach=60.0)
    far = np.isnan(H).mean(axis=1) > 0.3                        # (the map's edge runs along the road)
    for i, k in zip(*np.nonzero(np.isnan(H) & (ok & ~far)[:, None])):
        q = np.array([[*(p[i, :2] + left[i] * offs[k]), base[i]]])
        if np.isnan(T.down(q, above=30.0, reach=90.0)[0][0]):    # (not just inside a bank)
            # (behind the wall of a tunnel: a wall at both heights between the driver and the gap)
            o = np.array([[p[i, 0], p[i, 1], base[i] + h] for h in (0.5, 1.4)])
            t, hit, _ = T.cast(o, np.tile([*(left[i] * np.sign(offs[k])), 0.0], (2, 1)), abs(offs[k]) + 0.05, WALL)
            if (hit >= 0).all():
                continue
            found.append(("gap", float(q[0, 0]), float(q[0, 1]), float(offs[k]), "-", name))
    if name == "ideal line":
        return
    right = offs <= -1.5
    R_ = H[:, right][:, ::-1]                                   # from the lane outwards
    w = int(3.0 / 0.15)
    fall = np.nanmax(np.where(np.isnan(R_[:, w:]), -np.inf, R_[:, :-w] - R_[:, w:]), axis=1)
    level = np.abs(R_[:, 0] - base) < 0.6
    guard = np.zeros(n, bool)                                   # (a rail's beam hangs 0.45-0.78 m above the edge)
    for up in (0.35, 0.72):
        guard |= T.cast(np.column_stack([p[:, :2], base + up]), np.column_stack([-left, np.zeros(n)]), SIDE, WALL)[1] >= 0
    bad = ok & ~far & level & (fall > DROP) & ~guard
    bad &= np.convolve(bad, np.ones(9), "same") >= 7             # (ten metres of it, not one post missing)
    for i in np.flatnonzero(bad):
        found.append(("open drop", float(p[i, 0]), float(p[i, 1]), float(fall[i]), "-", name))


def ideal_colours(track: Path) -> float:
    """Share of the straights (radius > 400 m over 80 m) where the ideal line is not green."""
    f = track / "ai" / "fast_lane.ai"
    if not f.exists():
        return 0.0
    b = f.read_bytes()
    n = int(np.frombuffer(b, "<i4", 2)[1])
    e = np.frombuffer(b, "<f4", n * 18, 16 + n * 20 + 4).reshape(n, 18)
    s = np.frombuffer(b, "<f4", n * 5, 16).reshape(n, 5)[:, 3]
    k = max(1, int(40 / max(float(np.median(np.diff(s))), 0.1)))
    pad = np.pad(np.abs(e[:, 4]), k, mode="edge")
    straight = np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1).min(axis=1) > 400
    # (orange before a corner or a braking point and just behind it is meant to be there: ailine.colours)
    turn = (e[:, 2] > 0.1) | (np.abs(e[:, 4]) < 300)
    step = max(float(np.median(np.diff(s))), 0.1)
    near = np.convolve(turn.astype(float), np.ones(2 * int(70 / step) + 1), "same") > 0.5
    return float(((e[:, 1] < 0.9) & (e[:, 2] <= 0) & straight & ~near).sum() / max(straight.sum(), 1))


# points off per place (hard faults count in full, what one only sees counts per km of road)
HARD = {"track on road": 15.0, "wall": 5.0, "hole": 5.0, "low": 5.0, "step": 3.0, "no ground": 2.0, "jolt": 2.0,
        "thing": 2.0, "big mesh": 5.0}
SOFT = {"open drop": 4.0, "gap": 3.0, "hanging": 1.0}


def score(places, km, yellow) -> tuple[float, dict]:
    """(0..100, {what: points off}). 100 = none of the checks above finds anything."""
    c = Counter(q[0] for q in places)
    off = {k: HARD[k] * c[k] for k in HARD if c[k]}
    off.update({k: SOFT[k] * c[k] / max(km, 1.0) for k in SOFT if c[k]})
    if yellow > 0.02:
        off["ideal line not green on straights"] = min(10.0, 20.0 * yellow)
    return max(0.0, 100.0 - sum(off.values())), {k: round(v, 1) for k, v in off.items()}


def put_down(T: Track, n, found, seed=1):
    """A car on n random places of all roads and squares; returns how many were tried."""
    tri = np.flatnonzero((T.flag & ROAD) > 0)
    q = T.pos[T.idx[tri]].astype(float)
    nr = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    ar = np.linalg.norm(nr, axis=1)
    flat = np.abs(nr[:, 2]) > 0.9 * np.maximum(ar, 1e-12)
    q, ar = q[flat], ar[flat]
    rng = np.random.default_rng(seed)
    k = rng.choice(len(q), n, p=ar / ar.sum())
    u, w = rng.random(n), rng.random(n)
    f = u + w > 1
    u[f], w[f] = 1 - u[f], 1 - w[f]
    c = q[k, 0] + u[:, None] * (q[k, 1] - q[k, 0]) + w[:, None] * (q[k, 2] - q[k, 0])
    ang = rng.random(n) * 2 * np.pi
    d = np.column_stack([np.cos(ang), np.sin(ang)])
    left = np.column_stack([-d[:, 1], d[:, 0]])
    edge = np.zeros(n, bool)                   # the world ends here: nothing below 6 m around
    for o in np.array([[6, 0], [-6, 0], [0, 6], [0, -6], [4, 4], [4, -4], [-4, 4], [-4, -4]], float):
        z, _ = T.down(c + [o[0], o[1], 0], above=15, reach=40)
        edge |= np.isnan(z)
    # no car stands with its middle this close to a wall or a steep bank (the strip of footway behind a tunnel wall)
    for a in np.arange(8) * np.pi / 4:
        side = np.tile([np.cos(a), np.sin(a), 0.0], (n, 1))
        edge |= T.cast(c + [0, 0, 0.5], side, CLOSE, want=WALL | DRIVE)[1] >= 0
    miss = np.zeros(n)
    for ah, sd in WHEELS:
        z, _ = T.down(np.column_stack([c[:, :2] + d * ah + left * sd, c[:, 2]]), above=4.0, reach=90)      # (a bank beside the wheel is higher, not a hole)
        w = np.column_stack([d * ah + left * sd, np.zeros(n)])      # (a wheel behind a wall: no car stands so)
        _, wall = T.cast(c + [0, 0, 0.5], w, 1.0, want=WALL)[:2]
        miss += np.isnan(z) & (wall < 0)
    for i in np.flatnonzero((miss > 0) & ~edge):
        found.append(("no ground", float(c[i, 0]), float(c[i, 1]), miss[i], "-", "spot"))
    return int((~edge).sum())


def hanging(T: Track, found):
    """Asphalt, footways and track beds standing upright: a surface that jumps between two levels."""
    q = T.pos[T.idx]
    h = np.ptp(q[..., 2], axis=1)
    lim = np.array([1.2 if m[0].startswith("1ROAD") else 2.5 if m[0].startswith("1GRAVEL_b") else np.inf for m in T.mesh])
    for i in np.flatnonzero(h > lim[T.of]):
        c = q[i].mean(axis=0)
        found.append(("hanging", float(c[0]), float(c[1]), float(h[i]), T.name(i), "-"))


def group(found, gap=6.0):
    """Hits of one kind within gap of each other are one place: (kind, x, y, worst, hits, mesh, lane)."""
    out = []
    for kind in dict.fromkeys(f[0] for f in found):
        fs = [f for f in found if f[0] == kind]
        cells = {}
        for f in fs:
            cells.setdefault((int(f[1] // gap), int(f[2] // gap)), []).append(f)
        seen = set()
        for c in cells:
            if c in seen:
                continue
            todo, mine = [c], []
            seen.add(c)
            while todo:
                q = todo.pop()
                mine += cells[q]
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1):
                        r = (q[0] + a, q[1] + b)
                        if r in cells and r not in seen:
                            seen.add(r)
                            todo.append(r)
            worst = (min if kind in ("low", "wall", "thing") else max)(mine, key=lambda f: abs(f[3]))
            out.append((kind, round(worst[1], 1), round(worst[2], 1), round(worst[3], 3), len(mine),
                        Counter(f[4] for f in mine).most_common(1)[0][0], worst[5]))
    return out


def run(track, spots=20000, log=print):
    t0 = time.time()
    T = Track(track)
    t1 = time.time()
    found, km = [], 0.0
    ll = lanes(T.dir)
    for name, p, v in ll:
        km += drive(T, name, p, v, found) / 1000
        beside(T, name, p, v, found)
    found = [f for f in found if not (f[0] in ("thing", "low") and any(s in f[4] for s in PAINT))]
    tried = put_down(T, spots, found)
    hanging(T, found)
    count = Counter(T.mesh[k][0] for k in T.of)
    for nm, c in count.items():
        if c > MAX_TRIS and nm.startswith(("1ROAD", "1GRAVEL")):
            found.append(("big mesh", 0.0, 0.0, c, nm, "-"))
    places = group(found)
    pts, off = score(places, km, ideal_colours(T.dir))
    res = {"track": T.dir.name, "score": round(pts, 1), "off": off, "km": round(km, 1), "lanes": len(ll), "spots": tried, "triangles": len(T.idx),
           "load_s": round(t1 - t0, 1), "check_s": round(time.time() - t1, 1), "places": places}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{T.dir.name}.json").write_text(json.dumps(res, indent=1))
    log(f"== {T.dir.name}: SCORE {pts:.0f}/100 {off}; {km:.1f} km on {len(ll)} lanes, {tried} spots, load {res['load_s']} s, check {res['check_s']} s: "
        + (", ".join(f"{n} {k}" for k, n in Counter(q[0] for q in places).items()) or "nothing found"))
    for q in sorted(places, key=lambda q: (q[0], -q[4]))[:80]:
        log("   {:9s} ({:8.1f}, {:8.1f})  {:7.2f}  {:4d} hits  {:38s} {}".format(*q))
    return res


def main():
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    for t in [a for a in sys.argv[1:] if "=" not in a]:
        run(t, int(kw.get("spots", 20000)))


if __name__ == "__main__":
    main()
