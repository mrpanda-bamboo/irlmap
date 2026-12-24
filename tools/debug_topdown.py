"""Top-down debug render of road surfaces and buildings around a point.

usage: py tools/debug_topdown.py <request.json> <lat> <lon> [radius_m] [out.png]
Road triangles are drawn semi-transparent (folded triangles show up darker), centrelines in
blue, building footprints in red, the aerial image underneath.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from irlmap.pipeline import BuildRequest, Progress, _region_for  # noqa: E402
from irlmap.scene import roads as R  # noqa: E402
from irlmap.sources import imagery, osm  # noqa: E402
from irlmap.sources.elevation import DemStore  # noqa: E402
from irlmap.geo import TILE  # noqa: E402


def scene_parts(req_file):
    d = json.loads(Path(req_file).read_text(encoding="utf-8"))
    req = BuildRequest(d.get("title", "debug"), d["mode"], center=d.get("center"), size_m=d.get("size_m", 2048),
                       waypoints=d.get("waypoints", []), corridor_m=d.get("corridor_m", 250))
    region, rw, _, _ = _region_for(req, lambda m: None, Progress(None))
    dem = DemStore(region.frame, region.wgs84_bbox(margin=200), lambda m: None)
    data = osm.load_region(region, lambda m: None)
    roads = R.build(data.ways, region, rw)
    index = R.profiles(roads, dem, lambda m: None)
    return region, dem, data, roads, index


def render(region, data, roads, lat, lon, radius=120.0, px=1400, out="topdown.png"):
    cx, cy = region.frame.to_local(lat, lon)
    s = px / (2 * radius)
    to = lambda x, y: ((x - cx + radius) * s, (radius - (y - cy)) * s)
    img = Image.new("RGBA", (px, px), (40, 40, 40, 255))
    i0, i1 = int((cx - radius) // TILE), int((cx + radius) // TILE)
    j0, j1 = int((cy - radius) // TILE), int((cy + radius) // TILE)
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            if (i, j) not in region.tiles:
                continue
            tile = imagery.tile_image(region.frame, i, j, 512, 27).resize((int(TILE * s) + 1,) * 2)
            x, y = to(i * TILE, (j + 1) * TILE)
            img.paste(tile, (int(x), int(y)))
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for name, road, mesh in R.ribbons(roads):
        for part in mesh.parts.values() if hasattr(mesh, "parts") else [mesh]:
            pos = np.asarray(part.positions)
            for t in np.asarray(part.indices).reshape(-1, 3):
                pts = [to(*pos[k][:2]) for k in t]
                if all(abs(px_ - px / 2) > px for px_, _ in pts):
                    continue
                d.polygon(pts, fill=(255, 255, 255, 46), outline=(255, 255, 255, 70))
    for r in roads:
        d.line([to(*p) for p in r.pts], fill=(10, 132, 255, 255), width=2)
    for a in data.areas:
        if "building" in a.tags:
            for ring in a.outers:
                d.polygon([to(*p) for p in ring], outline=(255, 69, 58, 255))
    img.alpha_composite(lay)
    img.convert("RGB").save(out)
    return out


if __name__ == "__main__":
    region, dem, data, roads, index = scene_parts(sys.argv[1])
    print(render(region, data, roads, float(sys.argv[2]), float(sys.argv[3]),
                 float(sys.argv[4]) if len(sys.argv) > 4 else 120.0,
                 out=sys.argv[5] if len(sys.argv) > 5 else "topdown.png"))
