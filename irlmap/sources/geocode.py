"""Place search: swisstopo SearchServer (places and passes before addresses), then Nominatim."""

from __future__ import annotations

import json
import math
import re

from .. import net

SWISS = "https://api3.geo.admin.ch/rest/services/api/SearchServer"
NOMINATIM = "https://nominatim.openstreetmap.org/search"

# Gazetteer categories worth driving to, best first. Everything else (buildings, cable cars, ...) is dropped.
RANK = {"Strassenpass": 0, "Pass": 0, "Ort": 1, "Ortsteil": 2, "Quartier": 2, "Weiler": 2, "Siedlung": 2,
        "Haupthuegel": 3, "Huegel": 4, "Gipfel": 4, "Hauptgipfel": 4, "Alpiner Gipfel": 4, "See": 4,
        "Flurname swisstopo": 5, "Lokalname swisstopo": 5}
CATEGORY = {"Strassenpass": "Pass", "Pass": "Pass", "Ort": "Village", "Ortsteil": "District", "Quartier": "District",
            "Weiler": "Hamlet", "Siedlung": "Hamlet", "Haupthuegel": "Hill", "Huegel": "Hill", "Gipfel": "Peak",
            "Hauptgipfel": "Peak", "Alpiner Gipfel": "Peak", "See": "Lake", "Flurname swisstopo": "Place",
            "Lokalname swisstopo": "Place"}


def _parse(r):
    a = r.get("attrs", {})
    if "lat" not in a or "lon" not in a:
        return None
    label = re.sub(r"<[^>]+>", "", a.get("label", "")).strip()
    origin = a.get("origin", "")
    rank, cat, name, detail = 6, "", label, ""
    if origin == "gazetteer":
        m = re.match(r"^(.*?)\s+(\S.*?)\s+\(([A-Z,]+)\)(?:\s+-\s+(.*))?$", label)
        if not m:
            return None
        cats = [c for c in RANK if m.group(1) == c]
        if not cats:
            return None
        cat, name = cats[0], m.group(2)
        rank = RANK[cat]
        detail = " · ".join(x for x in (CATEGORY.get(cat, cat), m.group(3), m.group(4)) if x)
    elif origin == "gg25":
        rank, cat = 0, "Gemeinde"
        m = re.match(r"^(.*?)\s*\(([A-Z]+)\)$", label)
        name, detail = (m.group(1), f"Municipality · {m.group(2)}") if m else (label, "Municipality")
    elif origin == "zipcode":
        rank, cat = 2, "zip"
        m = re.match(r"^(\d{4})\s*-?\s*(.*)$", label)
        name, detail = (m.group(2), m.group(1)) if m else (label, "")
    elif origin == "address":
        rank, cat = 3, "address"
        m = re.match(r"^(.*?)\s+(\d{4}\s+.*)$", label)
        name, detail = (m.group(1), m.group(2)) if m else (label, "Address")
    return {"label": name, "detail": detail, "lat": float(a["lat"]), "lon": float(a["lon"]), "_rank": rank,
            "_cat": cat}


def _swiss(text, origins, limit):
    raw = net.fetch(SWISS, params={"searchText": text, "type": "locations", "origins": origins,
                                   "limit": limit, "sr": 4326}, suffix=".json", timeout=20)
    return [h for h in map(_parse, json.loads(raw).get("results", [])) if h]


def search(text: str, limit: int = 8) -> list[dict]:
    """Return [{label, detail, lat, lon}] for a free-text query or 'lat, lon'."""
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*[,; ]\s*(-?\d+(?:\.\d+)?)\s*$", text)
    if m:
        return [{"label": text.strip(), "detail": "Coordinates", "lat": float(m.group(1)), "lon": float(m.group(2))}]
    hits = []
    for origins in ("gg25,zipcode,gazetteer", "address"):
        try:
            hits += _swiss(text, origins, 30 if origins != "address" else 6)
        except Exception:
            pass
    # Municipality points are area centroids, often in a field; use the village centre of the same name.
    for h in hits:
        if h["_cat"] == "Gemeinde":
            village = [o for o in hits if o["label"] == h["label"] and o["_cat"] == "Ort"
                       and math.dist((o["lat"], o["lon"]), (h["lat"], h["lon"])) < 0.06]
            if village:
                h["lat"], h["lon"] = village[0]["lat"], village[0]["lon"]
    q = text.strip().lower()
    is_address = bool(re.search(r"\d", q)) and not re.fullmatch(r"\d{4}", q)
    for h in hits:
        n = h["label"].lower()
        h["_score"] = h["_rank"] - (2 if n == q else 1 if n.startswith(q) else 0)
        if is_address:
            h["_score"] += -4 if h["_cat"] == "address" else 0 if h["_cat"] == "zip" else 4
    hits.sort(key=lambda h: h["_score"])
    if not is_address:  # a few house numbers are enough when looking for a place
        addr = [h for h in hits if h["_rank"] == 3]
        hits = [h for h in hits if h["_rank"] != 3 or h in addr[:2]]
    out = []
    for h in hits:  # drop near-duplicates (e.g. "Pass" and "Strassenpass" of the same name)
        if any(o["label"] == h["label"] and math.dist((o["lat"], o["lon"]), (h["lat"], h["lon"])) < 0.04 for o in out):
            continue
        out.append({k: v for k, v in h.items() if not k.startswith("_")})
    if not out:
        try:
            raw = net.fetch(NOMINATIM, params={"q": text, "format": "json", "limit": limit, "countrycodes": "ch"},
                            suffix=".json", timeout=20)
            for r in json.loads(raw):
                name, _, rest = r.get("display_name", "").partition(", ")
                out.append({"label": name, "detail": rest, "lat": float(r["lat"]), "lon": float(r["lon"])})
        except Exception:
            pass
    return out[:limit]
