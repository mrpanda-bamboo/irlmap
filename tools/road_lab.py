"""Fast loop for road surface work: runs a request only up to the finished road profiles (cached
downloads, about a minute), builds the road ribbons and runs the surface step check on them, without
terrain, paving, buildings or export.

usage: py tools/road_lab.py tools/glarus_netstal.json [out.json]"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from irlmap import parallel, pipeline  # noqa: E402
from irlmap.geo import TILE  # noqa: E402
from irlmap.scene import roads as roads_mod, validate  # noqa: E402
from irlmap.sources import osm  # noqa: E402
from irlmap.sources.elevation import DemStore  # noqa: E402
import surface_check  # noqa: E402


def roads_for(req_path, log=print):
    req = pipeline.BuildRequest(**json.loads(Path(req_path).read_text(encoding="utf-8")))
    prog = pipeline.Progress(None)
    region, route_ways, _, _ = pipeline._region_for(req, log, prog)
    _, _, _, _, roads, index, _, report = pipeline.road_stage(region, route_ways, log, prog)
    log(validate.summary(report))
    for sp in report.spots:
        log("  spot", *sp)
    return region, roads, index


def ribbon_tris(roads, index):
    tris, ids, names = [], [], []
    for name, r, mesh in roads_mod.ribbons(roads, index=index):
        for mat, part in mesh.parts.items():
            p = np.asarray(part.positions, float)
            t = p[np.asarray(part.indices, int).reshape(-1, 3)]
            nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            t = t[np.hypot(nrm[:, 0], nrm[:, 1]) < surface_check.MAX_GRADE * np.abs(nrm[:, 2])]
            tris.append(t)
            ids.append(np.full(len(t), len(names), np.int32))
            names.append(f"{'1GRAVEL' if r.surface == 'gravel' else '1ROAD'}_{name}|{mat}")
    return np.concatenate(tris), np.concatenate(ids), names


def steps(tris, ids, names):
    cen = tris[:, :, :2].mean(1)
    cells = sorted({(int(a), int(b)) for a, b in np.floor(cen / surface_check.CELL).astype(int)})
    res = parallel.pmap_shared(surface_check._raster, (tris, ids), cells, chunksize=4)
    return surface_check._group([p for r in res for p in r], names)


if __name__ == "__main__":
    t0 = time.time()
    region, roads, index = roads_for(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if out:
        pickle.dump((region, roads), open(out.with_suffix(".pkl"), "wb"))
    t1 = time.time()
    tris, ids, names = ribbon_tris(roads, index)
    spots = steps(tris, ids, names)
    big = [s for s in spots if s["max_cm"] >= 5]
    multi = [s for s in big if len(s["meshes"]) > 1]
    print(f"roads {t1 - t0:.0f} s, check {time.time() - t1:.0f} s: {len(spots)} step spots, {len(big)} >= 5 cm "
          f"({len(multi)} between two roads), {sum(s['max_cm'] >= 10 for s in spots)} >= 10 cm")
    for s in sorted(big, key=lambda s: -s["max_cm"])[:25]:
        print(f"  ({s['x']:8.1f} {s['y']:8.1f})  {s['max_cm']:5.1f} cm  {s['cells']:4d}  {' / '.join(s['meshes'])}")
    if out:
        out.write_text(json.dumps(spots, indent=1), encoding="utf-8")
