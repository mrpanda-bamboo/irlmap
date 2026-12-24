"""Rebuild a track from a saved request: py tools/rebuild_request.py tools/<name>.json (installs into AC)."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
def main():
    from irlmap import pipeline, ac
    T = ac.ac_root() / "content" / "tracks"
    req = json.loads(open(sys.argv[1], encoding="utf-8").read())
    req = req.get("request", req)
    import inspect
    ok = set(inspect.signature(pipeline.BuildRequest).parameters)
    t0 = time.time()
    res = pipeline.build_track(pipeline.BuildRequest(**{k: v for k, v in req.items() if k in ok}), T, log=lambda m: print(m, flush=True))
    print(f"DONE {req.get(chr(116)+chr(105)+chr(116)+chr(108)+chr(101))} {time.time()-t0:.0f} s", flush=True)
if __name__ == "__main__":
    import multiprocessing; multiprocessing.freeze_support(); main()
