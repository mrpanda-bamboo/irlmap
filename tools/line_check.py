"""Does the ideal line lie on the road? py tools/line_check.py <track> ...
AC draws the line through a point every 5 m; each piece is compared with the surface below it (ray casting)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trackray import DRIVE, Track  # noqa: E402

from irlmap import ac  # noqa: E402


def points(f):
    b = f.read_bytes()
    n = int(np.frombuffer(b, "<i4", 2)[1])
    p = np.frombuffer(b, "<f4", n * 5, 16).reshape(n, 5).astype(float)
    return np.column_stack([p[:, 0], -p[:, 2], p[:, 1]]), p[:, 3]


def check(track):
    d = ac.tracks_dir() / track
    f = next((g for g in (d / "data/ideal_line.ai", d / "ai/fast_lane.ai") if g.exists() and g.stat().st_size > 100), None)
    if f is None:
        print(f"{track}: no ideal line")
        return
    p, s = points(f)
    q = np.arange(0.0, s[-1], 5.0)
    k = np.column_stack([np.interp(q, s, p[:, c]) for c in range(3)])
    at = np.arange(0, len(k) - 1, 0.2)
    m = np.column_stack([np.interp(at, np.arange(len(k)), k[:, c]) for c in range(3)])
    T = Track(d)
    t = T.bvh.cast(m + (0, 0, 1.0), (0.0, 0.0, -1.0), 20.0, DRIVE)[0].astype(float)
    up = np.where(np.isfinite(t) & (t < 20.0), t - 1.0, 20.0)
    hid = up >= 20.0                    # (under the ground: behind the finish, or an area without a course)
    if hid.all():
        print(f"{track}: {f.name}, hidden below the ground (no course)")
        return
    dive = np.flatnonzero(hid)
    seen = up[:max(dive[0] - 6, 1)] if len(dive) else up
    up, m = seen, m[:len(seen)]
    off = (up > 0.25) | (up < -0.02)
    print(f"{track}: {f.name}, {len(up)} m seen; above the road: start (first 100 m) {up[:100].min() * 100:.0f}..{up[:100].max() * 100:.0f} cm, "
          f"all: median {np.median(up) * 100:.0f}, 99 % {np.percentile(up, 99) * 100:.0f}, max {up.max() * 100:.0f} cm; {off.sum()} m off")
    last = -99
    for i in np.flatnonzero(off):
        if i - last > 20:
            print(f"   s {i} m ({m[i, 0]:.1f}, {m[i, 1]:.1f}) {up[i] * 100:.0f} cm")
        last = i


for a in sys.argv[1:]:
    check(a)
