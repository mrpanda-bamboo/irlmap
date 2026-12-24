"""New speeds and colours for the ideal line of finished tracks, without a rebuild.

    py tools/recolour_line.py [--dry] [track ...]      (no track: every irl_* track)

Reads position and radius from ai/fast_lane.ai and writes speed, gas and brake again (ailine.pace)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from irlmap import ac                       # noqa: E402
from irlmap.export import ailine            # noqa: E402


def recolour(f: Path, dry=False):
    b = bytearray(f.read_bytes())
    ver, n = np.frombuffer(b, "<i4", 2)
    if ver != 7 or len(b) < 16 + n * 20 + 4 + n * 72:
        raise ValueError(f"{f}: unknown format")
    s = np.frombuffer(b, "<f4", n * 5, 16).reshape(n, 5)[:, 3].astype(float)
    e = np.frombuffer(b, "<f4", n * 18, 16 + n * 20 + 4).reshape(n, 18).copy()
    v, gas, brake = ailine.pace(s, e[:, 4].astype(float))
    e[:, 0], e[:, 1], e[:, 2] = v, gas, brake
    if not dry:
        b[16 + n * 20 + 4:16 + n * 20 + 4 + n * 72] = e.astype("<f4").tobytes()
        ac.safe_write(f, bytes(b))
    ds = np.gradient(s)
    share = [float(ds[m].sum() / ds.sum()) for m in (brake > 0.1, (brake <= 0.1) & (gas <= 0.9), (brake <= 0.1) & (gas > 0.9))]
    changes = int((np.diff(np.where(brake > 0.1, 2, np.where(gas > 0.9, 0, 1))) != 0).sum())
    return share, changes / (s[-1] / 1000), s[-1] / 1000


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--dry"]
    root = ac.tracks_dir()
    for t in args or sorted(p.name for p in root.glob("irl_*")):
        f = root / t / "ai" / "fast_lane.ai"
        if f.exists():
            (r, o, g), ch, km = recolour(f, "--dry" in sys.argv)
            print(f"{t:22s} {km:5.1f} km  red {r:4.0%}  orange {o:4.0%}  green {g:4.0%}  {ch:4.1f} changes/km")
        else:
            print(f"{t:22s} no ideal line")
