"""Load the first build stages of a track request once and keep them in cache/scene_<name>.pkl, so
the later stages (paved areas, roadside, trees ...) can be tried out in seconds instead of a rebuild.

    py tools/scene_cache.py tools/glarus_netstal.json      # (re)creates the cache
    from tools.scene_cache import load; s = load("glarus_netstal")
"""

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from irlmap import pipeline  # noqa: E402
from irlmap.scene import roads as roads_mod  # noqa: E402
from irlmap.sources import osm  # noqa: E402
from irlmap.sources.elevation import DemStore  # noqa: E402
from irlmap.geo import TILE  # noqa: E402


def make(req_path):
    req = pipeline.BuildRequest(**json.loads(Path(req_path).read_text()))
    prog = pipeline.Progress(None)
    region, route_ways, _, _ = pipeline._region_for(req, print, prog)
    dem = DemStore(region.frame, region.wgs84_bbox(margin=200), print)
    keys = set()
    for (i, j) in region.tiles:
        keys.update(dem.km_tiles_for(i * TILE - 10, j * TILE - 10, (i + 1) * TILE + 10, (j + 1) * TILE + 10))
    dem.prefetch(sorted(keys))
    data = osm.load_region(region, print)
    roads = roads_mod.build(data.ways, region, route_ways)
    rings = [a.outers[0] for a in data.areas if "building" in a.tags and a.outers]
    roads_mod.fit_widths(roads, rings)
    index = roads_mod.profiles(roads, dem, print)
    road_tiles = pipeline.terrain_mod.road_tiles(region, index)
    ortho = pipeline._ortho(region, road_tiles, print, prog)
    out = {"region": region, "data": data, "roads": roads, "road_tiles": road_tiles,
           "ortho": {k: (v.tobytes(), v.size) for k, v in ortho.items()}}
    path = ROOT / "cache" / f"scene_{Path(req_path).stem}.pkl"
    path.write_bytes(pickle.dumps(out))
    print("saved", path)


def load(name):
    from PIL import Image
    s = pickle.loads((ROOT / "cache" / f"scene_{name}.pkl").read_bytes())
    s["ortho"] = {k: Image.frombytes("RGB", size, b) for k, (b, size) in s["ortho"].items()}
    s["index"] = roads_mod.SegmentIndex(s["roads"])
    return s


if __name__ == "__main__":
    make(sys.argv[1])
