"""Builds only a piece of a track (the tiles around some places) into %TEMP%/irlmap_section/<name>, same data and same
coordinates as the whole track: a fix can be judged after a minute instead of a whole build. Not installed in AC.

usage: py tools/section.py tools/<request>.json <name> <x,y> [<x,y> ...] [r=160]
full=1: roads of the whole map (about 2 min more): heights, laps and lanes exactly as in the full build.
snap=1: like full=1, but the finished roads are kept in <request>.roads.pkl and used again (delete it after a change
in roads.py): the next pieces take about a minute.
roads=1: only the roads (about 40 s), pickled to <name>.pkl there as (region, roads, index) to look into.
probe=<script.py>: stops at the trams and runs the script there (names: ways roads index ground surf net K).
then:  py tools/track_sim.py sec:<name>     (lanes that leave the piece are reported as holes there)
       py tools/render.py sec:<name> out.jpg "at:x,y,20" """

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(tempfile.gettempdir()) / "irlmap_section"      # (not in the project: OneDrive locks fresh files)
sys.path.insert(0, str(ROOT))


def main():
    import dataclasses

    import numpy as np

    from irlmap import parallel, pipeline
    from irlmap.export import assetto
    from irlmap.geo import TILE
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    req_file, name, *spots = [a for a in sys.argv[1:] if "=" not in a]
    rad = float(kw.get("r", 160))
    spots = [tuple(float(v) for v in s.split(",")) for s in spots]
    req = json.loads(Path(req_file).read_text(encoding="utf-8"))
    req = req.get("request", req)
    ok = {f.name for f in dataclasses.fields(pipeline.BuildRequest)}
    req = pipeline.BuildRequest(**{k: v for k, v in req.items() if k in ok})
    whole = {}
    region_for, osm_load, b3d_load = pipeline._region_for, pipeline.osm.load_region, pipeline.buildings3d.load

    def part(r, log, prog):
        region, ways, length, coords = region_for(r, log, prog)
        whole["r"] = region
        keep = set()
        for x, y in spots:
            for i, j in region.tiles:
                dx = max(i * TILE - x, 0, x - (i + 1) * TILE)
                dy = max(j * TILE - y, 0, y - (j + 1) * TILE)
                if np.hypot(dx, dy) < rad:
                    keep.add((i, j))
        log(f"Section: {len(keep)} of {len(region.tiles)} tiles")
        return dataclasses.replace(region, tiles=keep), ways, length, coords
    pipeline._region_for = part
    pipeline.osm.load_region = lambda region, log=print: osm_load(whole["r"], log)      # (the cached downloads)
    pipeline.buildings3d.load = lambda region, log=print: b3d_load(whole["r"], log)
    pipeline.farland.build = lambda *a, **k: None
    t0 = time.time()

    def log(m):
        print(f"{time.time() - t0:5.0f} s  {m}", flush=True)
    try:
        if kw.get("roads"):
            import pickle
            prog = pipeline.Progress(None, None)
            region, route_ways, *_ = pipeline._region_for(req, log, prog)
            dem, dsm, data, av0, roads, index, rings, report = pipeline.road_stage(region, route_ways, log, prog)
            out = OUT / f"{name}.pkl"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(pickle.dumps((region, roads, index)))
            log(f"DONE {out}")
            return
        if kw.get("snap"):
            import pickle
            keep = OUT / f"{Path(req_file).stem}.roads.pkl"
            src = [Path(pipeline.__file__).parent / p for p in ("sources/osm.py", "scene/roads.py")]
            newer = [p.name for p in src if keep.exists() and p.stat().st_mtime > keep.stat().st_mtime]
            if newer:
                log(f"NOTE: {keep.name} is older than {', '.join(newer)}: delete it if the change matters for the roads or map data")
            if not keep.exists():
                got = pipeline.road_stage(whole.get("r") or pipeline._region_for(req, log, pipeline.Progress(None, None)) and whole["r"],
                                          pipeline._region_for(req, log, pipeline.Progress(None, None))[1], log, pipeline.Progress(None, None))
                keep.parent.mkdir(parents=True, exist_ok=True)
                keep.write_bytes(pickle.dumps(got))
                log(f"Roads kept in {keep}")
                del got
            pipeline.road_stage = lambda *a: pickle.loads(keep.read_bytes())
        elif kw.get("full"):          # the roads (and so laps, lanes, heights) of the whole map, the ground of the piece
            stage = pipeline.road_stage
            pipeline.road_stage = lambda region, ways, log, prog: stage(whole["r"], ways, log, prog)
        if kw.get("probe"):           # a script run with the arguments of tram.build, then the end
            from irlmap.scene import tram

            def look(ways, roads, index, ground, pave_mesh, deck=None, log=print, net=None, plates=None):
                from irlmap.scene import signage, tracks as K
                surf = K.Surfaces(signage._drawn(roads, index), signage.DrawnSurface(None, None, meshes=[pave_mesh]))
                exec(compile(Path(kw["probe"]).read_text(encoding="utf-8"), kw["probe"], "exec"), dict(locals()))
                raise SystemExit
            tram.build = look
        scene = pipeline.build(req, log)
        out = OUT / name
        assetto.export(scene, out, log=log)
    finally:
        parallel.shutdown()
    log(f"DONE {out}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
