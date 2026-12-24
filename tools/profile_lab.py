"""Fast loop for road heights: keeps what roads.profiles() gets (roads with their widths, elevation models), then
runs only the height passes again (seconds instead of a build).

usage: py tools/profile_lab.py save tools/<request>.json <name>      (~2 min, once per request)
       from profile_lab import load, run                             (roads, index = run(name, log))"""
import copy
import dataclasses
import json
import pickle
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(tempfile.gettempdir()) / "irlmap_section"
sys.path.insert(0, str(ROOT))


class _Stop(Exception):
    pass


def save(req_file, name):
    from irlmap import pipeline
    req = json.loads(Path(req_file).read_text(encoding="utf-8"))
    req = req.get("request", req)
    ok = {f.name for f in dataclasses.fields(pipeline.BuildRequest)}
    req = pipeline.BuildRequest(**{k: v for k, v in req.items() if k in ok})
    log = lambda m: print(m, flush=True)  # noqa: E731

    def keep(roads, dem, log_=print, deck=None, rail_bridges=()):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{name}_in.pkl").write_bytes(pickle.dumps((roads, dem, deck.__self__, list(rail_bridges))))
        raise _Stop
    pipeline.roads_mod.profiles = keep
    prog = pipeline.Progress(None, None)
    region, ways, *_ = pipeline._region_for(req, log, prog)
    try:
        pipeline.road_stage(region, ways, log, prog)
    except _Stop:
        print("saved", OUT / f"{name}_in.pkl")


def load(name):
    return pickle.loads((OUT / f"{name}_in.pkl").read_bytes())


def run(name, log=print):
    from irlmap.scene import roads as R
    roads, dem, dsm, rails = load(name)
    roads = copy.deepcopy(roads)
    index = R.profiles(roads, dem, log, deck=dsm.sample, rail_bridges=rails)
    return roads, index


if __name__ == "__main__":
    save(sys.argv[2], sys.argv[3])
