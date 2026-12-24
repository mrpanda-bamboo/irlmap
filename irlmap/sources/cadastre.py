"""Land cover of the official Swiss cadastral survey (Amtliche Vermessung, AV), open data through the
geodienste.ch WFS: layer LCSF (Bodenbedeckung) with the cover type `Art` (Strasse_Weg, Trottoir,
Verkehrsinsel, uebrige_befestigte, Gebaeude, Gartenanlage, ...).

Used for the paved areas: the surveyed outlines of streets, junctions, squares and forecourts
instead of guessing them from the aerial photo. Fetched per 512 m cell (cached like every download);
polygons keep their holes (a street network polygon encloses whole blocks)."""

from __future__ import annotations

import json

import numpy as np

from .. import net
from ..geo import TILE, Region

URL = "https://geodienste.ch/db/av_0/deu"
CELL = 512.0
PAGE = 5000
PAVED = ("Strasse_Weg", "uebrige_befestigte")


def _url(e, n, start):
    return (f"{URL}?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature&TYPENAMES=ms:LCSF"
            f"&BBOX={e:.0f},{n:.0f},{e + CELL:.0f},{n + CELL:.0f},urn:ogc:def:crs:EPSG::2056"
            f"&COUNT={PAGE}&STARTINDEX={start}&OUTPUTFORMAT=geojson")


class LandCover:
    """polys[art] = [(outer, [holes])] in the local frame; covered = tiles whose cell has AV data."""

    def __init__(self):
        self.polys: dict[str, list] = {}
        self.covered: set = set()

    def paved(self):
        return [p for art in PAVED for p in self.polys.get(art, [])]

    def count(self, art):
        return len(self.polys.get(art, []))


def land_cover(region: Region, tiles, log=print, gate=None) -> LandCover | None:
    """AV land cover around `tiles` (local 128 m tiles), None if the service is not reachable."""
    fr = region.frame
    cell_of = {t: (int((fr.e0 + t[0] * TILE) // CELL), int((fr.n0 + t[1] * TILE) // CELL)) for t in tiles}
    cells = sorted(set(cell_of.values()))
    if not cells:
        return None
    try:
        pages = {c: [json.loads(b)] for c, b in zip(cells, net.fetch_many(
            [_url(c[0] * CELL, c[1] * CELL, 0) for c in cells], workers=8, suffix=".json", gate=gate))}
        for c in cells:                     # (more pages only in very dense cells)
            while len(pages[c][-1].get("features", [])) >= PAGE:
                pages[c].append(json.loads(net.fetch(_url(c[0] * CELL, c[1] * CELL, PAGE * len(pages[c])),
                                                     suffix=".json")))
    except (RuntimeError, ValueError) as e:
        log(f"Cadastral survey not available ({e}); paved areas from the aerial photo")
        return None
    out, seen, with_data = LandCover(), set(), set()
    for c, docs in pages.items():
        for doc in docs:
            for f in doc.get("features", []):
                with_data.add(c)
                g, art = f.get("geometry") or {}, (f.get("properties") or {}).get("Art")
                if not art:
                    continue
                polys = [g["coordinates"]] if g.get("type") == "Polygon" else \
                    g.get("coordinates", []) if g.get("type") == "MultiPolygon" else []
                for poly in polys:
                    if not poly or len(poly[0]) < 4:
                        continue
                    key = (art, tuple(poly[0][0][:2]), len(poly[0]))      # cells overlap at their borders
                    if key in seen:
                        continue
                    seen.add(key)
                    rings = [np.asarray(r, float)[:, :2] - (fr.e0, fr.n0) for r in poly]
                    out.polys.setdefault(art, []).append((rings[0], rings[1:]))
    out.covered = {t for t, c in cell_of.items() if c in with_data}
    return out
