"""Add photo spots to a built track's irlmap_shots.json (for tools/tour.py shoot).

usage: py tools/add_spots.py <track id> <spots file> [replace]
spots file: one spot per line  "name x y heading pitch [fov] [height] [level]"
  x, y    track local frame (east, north), as probe_spot / on_road_check print them
  heading compass degrees the camera looks to (0 = north, 90 = east), pitch degrees (- = down)
  height  eye height above the drivable surface there (default 1.3); a value > 30 is an absolute z
  level   'low' = the lowest drivable surface there (under a bridge), default the highest
Existing spots with the same name are replaced; 'replace' drops all others."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from irlmap.export.assetto import to_ac  # noqa: E402
from on_road_check import TRACKS, RoadSurface, _meshes  # noqa: E402


def surface_levels(rs: RoadSurface, x, y):
    hit, _ = rs.over(np.array([[x, y, 1e5]]), -1e6, 1e6)
    key = (int(math.floor(x / rs.CELL)), int(math.floor(y / rs.CELL)))
    ids = rs.cells.get(key)
    if ids is None:
        return []
    out = []
    for T in rs.T[ids]:
        a, b, c = T
        v0, v1, v2 = b[:2] - a[:2], c[:2] - a[:2], np.array([x, y]) - a[:2]
        den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-12:
            continue
        u = (v2[0] * v1[1] - v1[0] * v2[1]) / den
        v = (v0[0] * v2[1] - v2[0] * v0[1]) / den
        if u >= 0 and v >= 0 and u + v <= 1:
            out.append(a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]))
    return sorted(out)


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__)
        return
    d = TRACKS / a[0]
    meshes = list(_meshes(d))
    rs = RoadSurface(meshes)
    gs = RoadSurface(meshes, prefixes=("1GROUND_t",))        # (terrain where there is no road)
    f = d / "irlmap_shots.json"
    if "replace" in a and f.exists():      # (keep what was there: hand-made spots are hard to redo)
        (d / "irlmap_shots.json.bak").write_bytes(f.read_bytes())
    shots = [] if "replace" in a or not f.exists() else json.loads(f.read_text(encoding="utf-8"))
    for line in Path(a[1]).read_text(encoding="utf-8").splitlines():
        parts = line.split("#")[0].split()
        if len(parts) < 5:
            continue
        name, x, y, hd, pt = parts[0], *map(float, parts[1:5])
        fov = float(parts[5]) if len(parts) > 5 else 70.0
        h = float(parts[6]) if len(parts) > 6 else 1.3
        low = len(parts) > 7 and parts[7] == "low"
        if h > 30:
            z = h
        else:
            lv = surface_levels(rs, x, y) or surface_levels(gs, x, y)
            if not lv:
                print(f"{name}: no surface at {x} {y}, height taken as absolute 0 + {h}")
                lv = [0.0]
            z = (lv[0] if low else lv[-1]) + h
        hr, pr = math.radians(hd), math.radians(pt)
        look = np.array([math.sin(hr) * math.cos(pr), math.cos(hr) * math.cos(pr), math.sin(pr)])
        shots = [s for s in shots if s["name"] != name]
        shots.append({"name": name, "pos": [round(float(v), 2) for v in to_ac(np.array([[x, y, z]]))[0]],
                      "look": [round(float(v), 4) for v in to_ac(look[None])[0]], "fov": fov})
        print(f"{name}: eye at z {z:.2f}")
    f.write_text(json.dumps(shots, indent=1), encoding="utf-8")
    print(f"{len(shots)} spots in {f}")


if __name__ == "__main__":
    main()
