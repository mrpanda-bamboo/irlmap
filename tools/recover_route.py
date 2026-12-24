"""Recover the route of a road track built before irlmap.json stored the request.

Walks along the route roads in map.png (drawn opaque; other roads are translucent), starting
at AC_START_0 in its driving direction, and returns waypoints for the router.
usage: py tools/recover_route.py <track_id>
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from irlmap import ac, routing  # noqa: E402
from irlmap.export import kn5  # noqa: E402
from irlmap.geo import Frame, wgs84_to_lv95  # noqa: E402


def main(track):
    d = ac.tracks_dir() / track
    meta = json.loads((d / "irlmap.json").read_text(encoding="utf-8"))
    e, n = wgs84_to_lv95(meta["lat"], meta["lon"])
    frame = Frame(round(float(e) / 128) * 128, round(float(n) / 128) * 128)
    ini = ac.read_ini(d / "data" / "map.ini")["PARAMETERS"]
    sc, xo, zo = float(ini["SCALE_FACTOR"]), float(ini["X_OFFSET"]), float(ini["Z_OFFSET"])
    a = np.asarray(Image.open(d / "map.png"))[..., 3]
    mask = a > 200
    _, _, _, root = kn5.read(str(d / f"{track}.kn5"))
    start = next(nd for nd, _ in kn5.walk(root) if nd.name == "AC_START_0")
    m = np.asarray(start.matrix).reshape(4, 4)
    pos, fwd = m[3, :3], m[2, :3]                      # AC: row 3 = translation, row 2 = forward (+Z)
    px = np.array([(pos[0] + xo) / sc, (pos[2] + zo) / sc])
    # Close small gaps, then breadth-first search from the start: the farthest route pixel is the
    # finish, and walking back along the BFS tree gives the ordered centreline (robust in hairpins).
    from collections import deque
    grow = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            grow |= np.roll(np.roll(mask, dy, 0), dx, 1)
    ys, xs = np.nonzero(grow)
    s0 = (int(round(px[1])), int(round(px[0])))
    if not grow[s0]:
        k = np.argmin((ys - s0[0]) ** 2 + (xs - s0[1]) ** 2)
        s0 = (int(ys[k]), int(xs[k]))
    dist = np.full(grow.shape, -1, int)
    parent = {}
    dist[s0] = 0
    q = deque([s0])
    while q:
        y, x = q.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < grow.shape[0] and 0 <= nx < grow.shape[1] and grow[ny, nx] and dist[ny, nx] < 0:
                    dist[ny, nx] = dist[y, x] + 1
                    parent[(ny, nx)] = (y, x)
                    q.append((ny, nx))
    cur = tuple(np.unravel_index(np.argmax(np.where(mask, dist, -1)), dist.shape))
    path = [cur]
    while cur != s0:
        cur = parent[cur]
        path.append(cur)
    path = [(x, y) for y, x in reversed(path)]
    path = np.array(path)
    acx, acz = path[:, 0] * sc - xo, path[:, 1] * sc - zo
    lat, lon = frame.to_wgs84(acx, -acz)
    seg = np.r_[0, np.cumsum(np.hypot(np.diff(acx), np.diff(acz)))]
    picks = [0] + [int(np.searchsorted(seg, s)) for s in np.arange(1200, seg[-1], 1200)] + [len(seg) - 1]
    wps = [(float(lat[i]), float(lon[i])) for i in sorted(set(picks))]
    print(f"traced {seg[-1] / 1000:.1f} km, {len(wps)} waypoints")
    r = routing.route(wps, log=lambda m: None)
    print(f"rerouted: {r['length_m'] / 1000:.1f} km (original {meta['length_m'] / 1000:.1f} km)")
    print(json.dumps(wps))


if __name__ == "__main__":
    main(sys.argv[1])
