"""Judges the drives of tools/drivefilm.py by their numbers, before many pictures are made of them:

    py tools/filmcheck.py <scenes.json> <name> [<name> ...]

The own car: how far its outer side stays from the edge of the road (or how far it is off its lane), height over the
road, speed; every car: does it move evenly (jumps between two recorded moments)?"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from irlmap import ac  # noqa: E402

HALF = 0.98          # half the width of a car, m
LEAD = 40            # recorded moments before the film starts


def _off(P, line):
    """Signed distance of every point to a polyline (+ = right of it), and the height above it."""
    a, b = line[:-1], line[1:]
    d = b - a
    L2 = np.maximum((d[:, [0, 2]] ** 2).sum(1), 1e-9)
    out = np.zeros((len(P), 3))
    for k, p in enumerate(P):
        f = np.clip(((p - a)[:, [0, 2]] * d[:, [0, 2]]).sum(1) / L2, 0, 1)
        q = a + d * f[:, None]
        e = p - q
        dist = np.hypot(e[:, 0], e[:, 2]) + 3.0 * np.maximum(np.abs(e[:, 1]) - 2.0, 0)
        i = int(dist.argmin())
        out[k] = np.hypot(e[i, 0], e[i, 2]) * np.sign(d[i, 0] * e[i, 2] - d[i, 2] * e[i, 0]), e[i, 1], i + f[i]
    return out


def main(file, *names):
    film = json.loads(Path(file).read_text(encoding="utf-8"))
    bad = 0
    for name in names:
        c = {**film, **film["scenes"][name]}
        out = Path(tempfile.gettempdir()) / "irlmap_film" / name
        way = np.loadtxt(out / "way.txt", ndmin=2)
        way = way.reshape(len(way), -1, 3)
        data = ac.ac_root() / "content/tracks" / c["track"] / "data"
        lanes = json.loads((data / "irlmap_lanes.json").read_text())["lanes"]
        own = way[LEAD:, 0]
        v = np.linalg.norm(np.diff(own, axis=0), axis=1) * 3.6 / 0.015
        said = [f"{v.min():.0f}-{v.max():.0f} km/h"]
        if not c.get("path"):
            o = _off(own, np.array(lanes[c.get("lane", 0)]["p"], float).reshape(-1, 3))
            said.append(f"off the lane {o[:, 0].min():+.2f}..{o[:, 0].max():+.2f} m, height varies {np.ptp(o[:, 1]) * 100:.0f} cm")
            road = data / "irlmap_road.json"
            mode = json.loads((data.parent / "irlmap.json").read_text(encoding="utf-8"))
            if road.exists() and "area" not in str(mode.get("mode") or mode.get("request", {}).get("mode")):  # (an area's line is one lap only)
                r = json.loads(road.read_text())
                axis, hw = np.array(r["pts"], float), np.array(r["hw"], float)
                e = _off(own, axis)
                room = np.interp(e[:, 2], np.arange(len(hw)), hw) - np.abs(e[:, 0]) - HALF
                k = int(room.argmin())
                said.append(f"room to the road's edge at least {room[k]:+.2f} m (at {k / 60:.1f} s)")
                if room[k] < 0:
                    said.append("OFF THE ROAD")
                    bad += 1
        near = np.linalg.norm(way[LEAD:] - way[LEAD:, :1], axis=2)[1:-1] < 130        # (cars far off may be put elsewhere)
        jump = (np.abs(np.diff(way[LEAD:], n=2, axis=0)).max(axis=2) * near).max(axis=0) * 100
        said.append(f"jumps: own {jump[0]:.1f} cm" + (f", others up to {jump[1:].max():.1f} cm (car {jump[1:].argmax() + 1})" if len(jump) > 1 else ""))
        err = out / "error.txt"
        if err.exists():
            said.append("ERROR " + err.read_text())
        print(f"{name}: " + "; ".join(said))
    return bad


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
