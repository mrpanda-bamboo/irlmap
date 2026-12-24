"""Driving statistics: every drive started from the launcher (track, car, how long Assetto Corsa ran)
plus the distance the in-game timer app measured (apps/lua/irlmap_hud/stats.json, if it wrote one)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from . import DATA_ROOT, ac

FILE = DATA_ROOT / "stats.json"
_lock = threading.Lock()


def _load() -> dict:
    try:
        d = json.loads(FILE.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {"drives": []}
    except (OSError, ValueError):
        return {"drives": []}


def _save(d: dict):
    try:
        FILE.write_text(json.dumps(d, indent=1), encoding="utf-8")
    except OSError:
        pass


def record(track: str, car: str, start: float, seconds: float):
    with _lock:
        d = _load()
        d.setdefault("drives", []).append({"track": track, "car": car, "start": round(start), "s": round(seconds)})
        _save(d)


def watch(track: str, car: str, is_running=None, sleep=time.sleep, clock=time.time, wait_start=180, max_s=12 * 3600):
    """Wait for AC to start and to quit again, then record the drive (runs in a thread)."""
    is_running = is_running or ac.is_running
    t0 = clock()
    while not is_running():
        if clock() - t0 > wait_start:
            return None
        sleep(2)
    start = clock()
    while is_running() and clock() - start < max_s:
        sleep(5)
    seconds = clock() - start
    if seconds >= 20:                  # a start that failed at once is not a drive
        record(track, car, start, seconds)
    return seconds


def watch_async(track: str, car: str):
    threading.Thread(target=watch, args=(track, car), daemon=True).start()


def _distance() -> dict:
    """{track: metres} driven, as measured in game by the timer app."""
    root = ac.ac_root()
    if not root:
        return {}
    p = Path(root) / "apps" / "lua" / "irlmap_hud" / "stats.json"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return {str(k): float(v) for k, v in (d.get("distance") or {}).items()}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def summary(titles: dict | None = None) -> dict:
    """Totals and the most driven tracks and cars. titles: {track id: display name}."""
    titles = titles or {}
    drives = _load().get("drives", [])
    dist = _distance()
    per_track, per_car = {}, {}
    for d in drives:
        t = per_track.setdefault(d["track"], {"drives": 0, "s": 0})
        t["drives"] += 1
        t["s"] += d["s"]
        c = per_car.setdefault(d["car"], {"drives": 0, "s": 0})
        c["drives"] += 1
        c["s"] += d["s"]
    tracks = sorted(({"id": k, "title": titles.get(k, k), **v, "m": round(dist.get(k, 0))}
                     for k, v in per_track.items()), key=lambda x: -x["s"])
    cars = sorted(({"id": k, **v} for k, v in per_car.items()), key=lambda x: -x["s"])
    return {"drives": len(drives), "seconds": sum(d["s"] for d in drives), "metres": round(sum(dist.values())),
            "tracks": tracks[:5], "cars": cars[:5], "last": drives[-1] if drives else None,
            "first": drives[0]["start"] if drives else None}


def reset():
    with _lock:
        _save({"drives": []})
