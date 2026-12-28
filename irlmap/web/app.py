"""irlmap launcher: build tracks from a map and start them in Assetto Corsa."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, request, send_file, send_from_directory

from .. import DATA_ROOT, ac, applog, course, gamecfg, pipeline, routing, stats, suggest
from ..version import CHANGELOG, GENERATOR, VERSION
from ..geo import in_switzerland, square_region
from ..sources.geocode import search

STATIC = Path(__file__).resolve().parent / "static"
SETTINGS = DATA_ROOT / "settings.json"

app = Flask(__name__, static_folder=None)
jobs: dict[str, dict] = {}
build_lock = threading.Lock()
_cars_cache: list | None = None


# Launcher preferences (settings.json). Assetto Corsa's own settings live in its cfg folder (gamecfg).
DEFAULTS = {
    "theme": "system", "accent": "blue", "look": "classic", "start_view": "library", "confirm_delete": True,
    "corridor": 250, "area_size": 2048, "nation": "SUI", "time_mult": 1, "ambient": 20, "grip": 100,
    "penalties": False, "install_apps": True, "traffic": "off", "build_speed": "gentle",
    "input": "wheel", "keys": {k: v for k, v in ac.DEFAULT_KEYS.items()},
    "app_keys": {"freecam": 0x46, "watch": 0x54, "watch_reset": 0x59, "reset_car": 0x52},
    "ac_path": "",
    "hud": {"speedo": {"enabled": True, "style": "dial", "scale": 1.0, "opacity": 0.85, "rpm": True,
                       "shift_light": True, "gear": True, "fuel": True},
            "timer": {"auto_open": True, "auto_reset": True, "refuel": True}},
}
LOOKS = ("classic", "telemetry", "glass")   # launcher looks: current, 4b Telemetry, 5b Liquid Glass
PREF_KEYS = set(DEFAULTS) | {"driver", "car", "skin", "time", "weather", "cinematic", "vr"}
APP_KEYS = ("freecam", "watch", "watch_reset", "reset_car")
HISTORY = DATA_ROOT / "build_times.json"   # learnt stage durations (better time-left estimates)


def _settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except Exception:
        return {}


LIVE_KEYS = {"timer": ("auto_open", "auto_reset", "refuel"), "speedo": ("enabled", "style", "scale", "opacity")}


def _merge_live() -> None:
    """Take over what was changed in the game with the irlmap Settings app (apps/lua/irlmap_options/live.json)
    into settings.json; the file is removed then, the app writes it anew at the next start from config.json."""
    root = ac.ac_root()
    f = root / "apps" / "lua" / "irlmap_options" / "live.json" if root else None
    if not f or not f.exists():
        return
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        live = data.get("hud") or {}
        s = _settings()
        if data.get("traffic") in ac.TRAFFIC_LEVELS:     # chosen in the game for the next drive
            s["traffic"] = data["traffic"]
        hud = s.setdefault("hud", {})
        for app_id, keys in LIVE_KEYS.items():
            conf = live.get(app_id)
            if isinstance(conf, dict):
                hud.setdefault(app_id, {}).update({k: conf[k] for k in keys if k in conf})
        SETTINGS.write_text(json.dumps(s, indent=2), encoding="utf-8")
        f.unlink()
    except (OSError, ValueError, AttributeError) as exc:
        applog.log.warning("in-game settings not taken over: %s", exc)


def _prefs() -> dict:
    """Settings with defaults filled in (nested HUD settings merged key by key)."""
    _merge_live()
    saved = _settings()
    if "input" not in saved and "keyboard" in saved:      # before 2.5: keyboard on/off
        saved["input"] = "keyboard" if saved["keyboard"] else "wheel"
    if isinstance(saved.get("vr"), bool):                  # before 2.5: VR on/off (Meta Quest)
        saved["vr"] = "oculus" if saved["vr"] else "off"
    saved.pop("keyboard", None)
    s = {**DEFAULTS, **saved}
    s["keys"] = {**DEFAULTS["keys"], **(saved.get("keys") or {})}
    s["app_keys"] = {**DEFAULTS["app_keys"], **(saved.get("app_keys") or {})}
    hud = json.loads(json.dumps(DEFAULTS["hud"]))
    for app_id, conf in (_settings().get("hud") or {}).items():
        hud.setdefault(app_id, {}).update(conf)
    s["hud"] = hud
    return s


def _save_settings(**kw):
    s = _settings()
    s.update(kw)
    SETTINGS.write_text(json.dumps(s, indent=2), encoding="utf-8")
    if "ac_path" in kw:
        _apply_ac_path()


def _apply_ac_path():
    """A hand-picked Assetto Corsa folder (Settings > Assetto Corsa) wins over the Steam search."""
    ac.ROOT_OVERRIDE = ac.valid_root(_settings().get("ac_path"))


try:
    _apply_ac_path()
except Exception:   # a broken settings file must not stop the launcher
    pass


# The launcher API listens on localhost only, but a web page open in any browser can still send
# "simple" cross-site requests to it (POST with text/plain, no preflight). Writes therefore need a JSON
# body and, when the browser names an origin, it must be the launcher itself.
LOCAL_ORIGINS = ("http://127.0.0.1", "http://localhost")


@app.after_request
def _no_cache_api(resp):
    # the window (WebView2) must never show an old track list or job state from its HTTP cache
    if request.path.startswith("/api/") and not request.path.endswith(".png"):
        resp.headers["Cache-Control"] = "no-store"
    elif request.path == "/" or request.path.startswith("/static/"):
        # (the page itself: always asked again, so an update never runs with last version's CSS/JS -
        # an old looks.css kept Liquid Glass light in dark mode)
        resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.before_request
def _same_origin_only():
    if request.method in ("GET", "HEAD", "OPTIONS") or not request.path.startswith("/api/"):
        return None
    origin = request.headers.get("Origin")
    if origin and origin != "null" and not any(origin == o or origin.startswith(o + ":") for o in LOCAL_ORIGINS):
        return jsonify({"error": "Requests from other web sites are not allowed."}), 403
    if request.method == "POST" and not request.is_json:
        return jsonify({"error": "Expected a JSON request."}), 415
    return None


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/static/<path:p>")
def static_files(p):
    return send_from_directory(STATIC, p)


# -- library -------------------------------------------------------------------
@app.get("/api/tracks")
def api_tracks():
    return jsonify(ac.our_tracks())


@app.get("/api/tracks/<tid>/<kind>.png")
def api_track_image(tid, kind):
    if kind not in ("preview", "outline"):
        abort(404)
    p = ac.tracks_dir() / tid / "ui" / f"{kind}.png"
    return send_file(p) if p.exists() else abort(404)


@app.get("/api/tracks/<tid>/meta")
def api_track_meta(tid):
    p = ac.tracks_dir() / tid / "irlmap.json"
    return send_file(p) if p.exists() else abort(404)


def road_profile(d: Path, n: int = 600) -> dict | None:
    """Elevation, gradient and corner sharpness along a road track, from the built road
    (data/irlmap_road.json: AC points x, height, z every few metres)."""
    try:
        road = json.loads((d / "data" / "irlmap_road.json").read_text(encoding="utf-8"))
        pts = [(float(p[0]), float(p[1]), float(p[2])) for p in road["pts"]]
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None
    if len(pts) < 8:
        return None
    import math
    s = [0.0]
    for a, b in zip(pts, pts[1:]):
        s.append(s[-1] + math.hypot(b[0] - a[0], b[2] - a[2]))
    z = [p[1] for p in pts]
    k = 5                                   # +-5 points (about 20 m) for gradient and curvature
    grade, curv = [], []
    for i in range(len(pts)):
        a, b = max(0, i - k), min(len(pts) - 1, i + k)
        ds = max(1e-3, s[b] - s[a])
        grade.append(100.0 * (z[b] - z[a]) / ds)
        if 0 < i < len(pts) - 1:
            h1 = math.atan2(pts[i][2] - pts[a][2], pts[i][0] - pts[a][0])
            h2 = math.atan2(pts[b][2] - pts[i][2], pts[b][0] - pts[i][0])
            dh = (h2 - h1 + math.pi) % (2 * math.pi) - math.pi
            curv.append(abs(dh) / ds * 2)
        else:
            curv.append(0.0)
    climb = sum(max(0.0, z[min(len(z) - 1, i + 5)] - z[i]) for i in range(0, len(z), 5))
    idx = [round(i * (len(pts) - 1) / (n - 1)) for i in range(n)] if len(pts) > n else list(range(len(pts)))
    r = lambda v, q=1: round(v, q)
    return {"length_m": r(s[-1], 0), "climb_m": r(climb, 0), "min_m": r(min(z), 0), "max_m": r(max(z), 0),
            "s": [r(s[i], 0) for i in idx], "z": [r(z[i]) for i in idx],
            "grade": [r(max(grade[j] for j in range(max(0, i - 2), min(len(pts), i + 3)))
                        if grade[i] >= 0 else min(grade[j] for j in range(max(0, i - 2), min(len(pts), i + 3))))
                      for i in idx],
            "curv": [r(max(curv[j] for j in range(max(0, i - 3), min(len(pts), i + 4))), 4) for i in idx]}


@app.get("/api/tracks/<tid>/profile")
def api_track_profile(tid):
    p = road_profile(_own_track(tid))
    return jsonify(p) if p else (jsonify({"error": "no road profile"}), 404)


def _own_track(tid):
    d = ac.tracks_dir() / Path(tid).name
    if not (d / "irlmap.json").exists():
        abort(404)
    return d


@app.get("/api/tracks/<tid>/course")
def api_course(tid):
    c = course.read_course(_own_track(tid))
    return jsonify(c) if c else (jsonify({"error": "Rebuild this track to set start and finish."}), 409)


@app.post("/api/tracks/<tid>/course")
def api_course_set(tid):
    d = _own_track(tid)
    body = request.get_json(force=True)
    try:
        if body.get("reset"):
            course.reset_course(d)
        else:
            c = course.set_course(d, tuple(map(float, body["start"])), tuple(map(float, body["finish"])),
                                  save=not body.get("preview"),
                                  via=[(float(a), float(b)) for a, b in (body.get("via") or [])[:20]])
            if body.get("preview"):          # (the way between two places of an area, before it is saved)
                return jsonify(course.read_course(d, c))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(course.read_course(d))


@app.delete("/api/tracks/<tid>")
def api_delete(tid):
    d = ac.tracks_dir() / tid
    if not (d / "irlmap.json").exists():  # only ever delete our own tracks
        abort(404)
    shutil.rmtree(d)
    applog.log.info("Track deleted: %s", tid)
    return jsonify({"ok": True})


@app.post("/api/tracks/<tid>/rebuild")
def api_rebuild(tid):
    """Build a track again from the request it was made with (with the current generator)."""
    p = ac.tracks_dir() / Path(tid).name / "irlmap.json"
    if not p.exists():
        abort(404)
    r = json.loads(p.read_text(encoding="utf-8")).get("request") or {}
    if r.get("mode") == "route" and len(r.get("waypoints") or []) >= 2:
        d = {"mode": "route", "title": r["title"], "waypoints": r["waypoints"], "corridor": r.get("corridor_m", 250)}
    elif r.get("mode") == "area" and r.get("center"):
        d = {"mode": "area", "title": r["title"], "center": r["center"], "size": r.get("size_m", 2048)}
    else:
        return jsonify({"error": "This track was built before irlmap saved its build settings, so it cannot be "
                                 "rebuilt automatically. Build it again under New Track."}), 409
    return jsonify({"id": _start(d)})


@app.get("/api/cars")
def api_cars():
    """All cars incl. DLC ones the user does not own (installed=false, with a store link)."""
    global _cars_cache
    if _cars_cache is None:
        _cars_cache = ac.cars(include_locked=True)
    return jsonify(_cars_cache)


@app.get("/api/cars/<car>/<skin>/preview.jpg")
def api_car_preview(car, skin):
    p = ac.car_preview(car, skin)
    return send_file(p, max_age=86400) if p else abort(404)


@app.get("/api/cars/<car>/<skin>/livery.png")
def api_car_livery(car, skin):
    p = ac.car_livery(car, skin)
    return send_file(p, max_age=86400) if p else abort(404)


@app.post("/api/open")
def api_open():
    """Open a store page in the system browser (the app window itself never navigates away)."""
    url = str(request.get_json(force=True).get("url", ""))
    if not url.startswith(("https://store.steampowered.com/", "steam://")):
        abort(400)
    webbrowser.open(url)
    return jsonify({"ok": True})


@app.get("/api/weathers")
def api_weathers():
    from .. import weather
    return jsonify(weather.choices())


@app.get("/api/settings")
def api_settings():
    s = _prefs()
    s.setdefault("driver", _driver_name())
    if s.get("vr") not in ac.VR_MODES:
        s["vr"] = ac.vr_mode()            # first start: as AC is set up now
    s["ac_found"] = str(ac.ac_root() or "")
    return jsonify(s)


@app.post("/api/settings")
def api_settings_save():
    d = request.get_json(force=True)
    bad = set(d) - PREF_KEYS
    if bad:
        return jsonify({"error": f"Unknown settings: {', '.join(sorted(bad))}"}), 400
    if "nation" in d:
        d["nation"] = str(d["nation"]).upper()[:3]
    if "driver" in d:
        d["driver"] = str(d["driver"]).strip()[:40] or "Driver"
    if "vr" in d and d["vr"] not in ac.VR_MODES:
        return jsonify({"error": "VR must be off, oculus or openvr"}), 400
    if "input" in d and d["input"] not in ("wheel", "keyboard", "gamepad"):
        return jsonify({"error": "Controls must be wheel, keyboard or gamepad"}), 400
    if "look" in d and d["look"] not in LOOKS:
        return jsonify({"error": "Look must be classic, telemetry or glass"}), 400
    if "traffic" in d and d["traffic"] not in ac.TRAFFIC_LEVELS:
        return jsonify({"error": "Traffic must be off, light, normal or heavy"}), 400
    for name, allowed in (("keys", ac.DEFAULT_KEYS), ("app_keys", APP_KEYS)):
        if name in d:
            try:
                d[name] = {k: int(v) for k, v in dict(d[name]).items() if k in allowed and 0 < int(v) < 256}
            except (TypeError, ValueError):
                return jsonify({"error": f"Invalid key binding in {name}"}), 400
    if "ac_path" in d:
        d["ac_path"] = str(d["ac_path"] or "").strip()
        if d["ac_path"] and not ac.valid_root(d["ac_path"]):
            return jsonify({"error": "No acs.exe in that folder. Pick the Assetto Corsa folder or its acs.exe."}), 400
    _save_settings(**d)
    out = _prefs()
    out["ac_found"] = str(ac.ac_root() or "")
    return jsonify(out)


@app.post("/api/settings/reset")
def api_settings_reset():
    """Launcher preferences back to the defaults (car, driver and the last session are kept)."""
    keep = {k: v for k, v in _settings().items() if k in ("car", "skin", "driver", "time", "weather")}
    SETTINGS.write_text(json.dumps(keep, indent=2), encoding="utf-8")
    return jsonify(_prefs())


# -- Assetto Corsa's own settings ----------------------------------------------------
@app.get("/api/game-settings")
def api_game_settings():
    return jsonify({"schema": gamecfg.schema(), "values": gamecfg.read_all(), "running": ac.is_running(),
                    "cfg": str(ac.cfg_dir())})


@app.post("/api/game-settings")
def api_game_settings_save():
    try:
        written = gamecfg.write(request.get_json(force=True))
    except (KeyError, ValueError) as exc:
        return jsonify({"error": f"Invalid setting: {exc}"}), 400
    applog.log.info("Game settings changed: %s", written)
    return jsonify({"written": written, "values": gamecfg.read_all()})


@app.post("/api/restore-ac")
def api_restore_ac():
    done = gamecfg.restore_originals()
    applog.log.info("Restored original AC settings: %s", done)
    return jsonify({"restored": done})


# -- logs, versions, maintenance -------------------------------------------------------
@app.get("/api/logs")
def api_logs():
    return jsonify(applog.sources())


@app.get("/api/logs/read")
def api_log_read():
    try:
        return jsonify(applog.read(request.args.get("source", "launcher"), int(request.args.get("lines", 800)),
                                   request.args.get("level", "all"), request.args.get("q", "")))
    except KeyError:
        abort(404)


_cache_size = {"bytes": None, "at": 0.0}


def _measure_cache():
    total = 0
    for root, _, files in os.walk(DATA_ROOT / "cache"):
        for f in files:
            try:
                total += os.stat(os.path.join(root, f)).st_size
            except OSError:
                pass
    _cache_size.update(bytes=total, at=time.time())


@app.get("/api/ostheme")
def api_ostheme():
    """Windows' own app theme: WebView2 does not always pass it on as prefers-color-scheme (user feedback: "System"
    stayed light on a dark Windows)."""
    return jsonify({"dark": _theme_background() == "#000000"})


@app.get("/api/about")
def api_about():
    if _cache_size["bytes"] is None or time.time() - _cache_size["at"] > 120:
        threading.Thread(target=_measure_cache, daemon=True).start()
    import platform
    import sys
    from .. import native
    return jsonify({"version": VERSION, "generator": GENERATOR, "changelog": CHANGELOG,
                    "native": native.lib is not None,
                    "python": platform.python_version(), "windows": platform.version(),
                    "frozen": bool(getattr(sys, "frozen", False)), "ac": str(ac.ac_root() or ""),
                    "cfg": str(ac.cfg_dir()), "data": str(DATA_ROOT), "logs": str(applog.LOG_DIR),
                    "cache_bytes": _cache_size["bytes"], "versions": ac.versions(),
                    "tracks": len(ac.our_tracks())})


FOLDERS = {"logs": lambda: applog.LOG_DIR, "cache": lambda: DATA_ROOT / "cache", "cfg": ac.cfg_dir,
           "tracks": ac.tracks_dir, "ac": ac.ac_root, "data": lambda: DATA_ROOT}


@app.post("/api/open-folder")
def api_open_folder():
    which = str(request.get_json(force=True).get("which", ""))
    if which.startswith("track:"):
        d = ac.tracks_dir() / Path(which[6:]).name
        if not (d / "irlmap.json").exists():
            abort(404)
    elif which in FOLDERS:
        d = Path(FOLDERS[which]())
    else:
        abort(400)
    d.mkdir(parents=True, exist_ok=True)
    os.startfile(d)  # noqa: S606 (a fixed local folder)
    return jsonify({"ok": True})


@app.post("/api/cache/clear")
def api_cache_clear():
    """Delete downloaded map data (elevation, aerial photos, OpenStreetMap). The next builds download
    what they need again."""
    root = DATA_ROOT / "cache"
    freed = 0
    for child in root.iterdir() if root.exists() else []:
        if child.name in ("cars.json", "shots"):
            continue
        try:
            if child.is_dir():
                for r, _, files in os.walk(child):
                    freed += sum(os.stat(os.path.join(r, f)).st_size for f in files)
                shutil.rmtree(child, ignore_errors=True)
            else:
                freed += child.stat().st_size
                child.unlink()
        except OSError:
            pass
    applog.log.info("Map cache cleared: %.0f MB", freed / 1e6)
    _cache_size.update(bytes=None)
    return jsonify({"freed": freed})


def _driver_name():
    try:
        cp = ac.read_ini(ac.cfg_dir() / "race.ini")
        return cp.get("CAR_0", "DRIVER_NAME", fallback="Driver") or "Driver"
    except Exception:
        return "Driver"


VR_NAMES = {"oculus": "the Meta Quest app (Link or Air Link)", "openvr": "SteamVR"}


@app.post("/api/launch")
def api_launch():
    d = request.get_json(force=True)
    if ac.is_running():
        return jsonify({"ok": False, "error": "Assetto Corsa is already running."}), 409
    if not ac.ac_root():
        return jsonify({"ok": False, "error": "Assetto Corsa was not found. Choose its folder in Settings."}), 409
    _save_settings(car=d["car"], skin=d["skin"], time=d.get("time", 780), weather=d.get("weather", "clear"))
    s = _prefs()
    vr = s["vr"] if s.get("vr") in ac.VR_MODES else ac.vr_mode()
    if vr != "off" and not ac.vr_runtime(vr):
        return jsonify({"ok": False, "error": f"VR is on, but {VR_NAMES[vr]} is not running. Start it and "
                                              "connect the headset, or switch VR off in Settings."}), 409
    session = {k: s[k] for k in ac.SESSION_DEFAULTS}
    hud = {**s["hud"], "speedo": {**s["hud"]["speedo"], "mph": ac.mph()},
           "timer": {**s["hud"]["timer"], "keys": {k: s["app_keys"][k] for k in ("watch", "watch_reset", "reset_car")}},
           "freecam": {"key": s["app_keys"]["freecam"]}}
    t0 = time.perf_counter()
    try:
        traffic = ac.traffic_cars(s.get("traffic", "off"), d["track"], installed={c["id"]: c for c in (_cars_cache or ac.cars())
                                                                  if c.get("installed", True)})
    except (OSError, ValueError, TypeError) as exc:
        applog.log.warning("No traffic: %s", exc)
        traffic = []
    if s["hud"]["timer"].get("refuel", True) and not s.get("fuel_use_once"):
        # petrol stations are of no use while AC burns no fuel: switched on once, the user's own choice from then on
        try:
            gamecfg.write({"fuel": True})
            _save_settings(fuel_use_once=True)
        except (OSError, KeyError) as exc:
            applog.log.warning("fuel use not switched on: %s", exc)
    ac.remove_test_apps()
    if not ac.ensure_steam():
        return jsonify({"ok": False, "error": "Steam is not signed in (it is starting, restarting or offline). "
                                              "Wait until Steam shows your library, then press Drive again."}), 409
    try:
        ac.launch(d["track"], d["car"], d["skin"], driver=s.get("driver") or _driver_name(),
                  time_of_day_min=int(d.get("time", 780)), weather=d.get("weather", "clear"),
                  cinematic=s.get("cinematic") is not False, keyboard=s["input"], keys=s["keys"], vr=vr,
                  session=session, hud=hud, traffic=traffic, traffic_level=s.get("traffic", "off"))
    except OSError as exc:
        applog.log.error("Could not start Assetto Corsa: %s", exc)
        return jsonify({"ok": False, "error": f"Could not start Assetto Corsa: {exc}"}), 500
    stats.watch_async(d["track"], d["car"])
    applog.log.info("Launch %s with %s/%s (vr=%s, input=%s, traffic=%d cars) prepared in %.0f ms", d["track"],
                    d["car"], d["skin"], vr, s["input"], len(traffic), (time.perf_counter() - t0) * 1000)
    return jsonify({"ok": True})


@app.get("/api/stats")
def api_stats():
    try:
        titles = {t["id"]: t.get("title", t["id"]) for t in ac.our_tracks()}
    except (OSError, TypeError, ValueError):   # AC not found
        titles = {}
    return jsonify(stats.summary(titles))


@app.post("/api/stats/reset")
def api_stats_reset():
    stats.reset()
    return jsonify({"ok": True})


@app.get("/api/status")
def api_status():
    return jsonify({"running": ac.is_running(), "ac": str(ac.ac_root() or "")})


# -- map tools -------------------------------------------------------------------
@app.get("/api/search")
def api_search():
    q = request.args.get("q", "").strip()
    if len(q) < 2:
        return jsonify([])
    return jsonify([h for h in search(q) if in_switzerland(h["lat"], h["lon"])])


@app.post("/api/route")
def api_route():
    d = request.get_json(force=True)
    try:
        r = routing.route([tuple(p) for p in d["waypoints"]], log=lambda m: None)
    except routing.RouteError as exc:
        return jsonify({"error": str(exc)}), 400
    r.pop("way_ids", None)
    return jsonify(r)


@app.get("/api/suggest")
def api_suggest():
    lat, lon = float(request.args["lat"]), float(request.args["lon"])
    if not in_switzerland(lat, lon):
        return jsonify({"error": "Suggestions are only available inside Switzerland."}), 400
    try:
        return jsonify(suggest.near(lat, lon, radius_m=12000, log=lambda m: None))
    except Exception as exc:
        return jsonify({"error": f"No suggestions right now ({exc})."}), 502


@app.get("/api/footprint")
def api_footprint():
    lat, lon = float(request.args["lat"]), float(request.args["lon"])
    size = min(int(request.args.get("size", 2048)), pipeline.MAX_AREA_M)
    reg = square_region(lat, lon, size)
    x0, y0, x1, y1 = reg.bounds
    la, lo = reg.frame.to_wgs84([x0, x1, x1, x0], [y0, y0, y1, y1])
    return jsonify({"corners": [[float(b), float(a)] for a, b in zip(la, lo)], "tiles": len(reg.tiles)})


# -- builds ------------------------------------------------------------------------
# One build runs at a time; others wait in the queue. Every job can be paused, resumed, cancelled
# or edited (a queued job is changed in place, a running one is cancelled and queued again).
CORRIDOR_M = (100, 500)  # (as the slider in the launcher)    # surroundings width either side of a road track (m)


def _request(d: dict) -> pipeline.BuildRequest:
    title = (d.get("title") or "").strip() or "New track"
    if d["mode"] == "route":
        return pipeline.BuildRequest(title, "route", waypoints=[tuple(p) for p in d["waypoints"]],
                                     corridor_m=int(np.clip(int(d.get("corridor", 250)), *CORRIDOR_M)))
    return pipeline.BuildRequest(title, "area", center=tuple(d["center"]),
                                 size_m=int(np.clip(int(d.get("size", 2048)), 512, pipeline.MAX_AREA_M)))


def _run(job_id: str):
    job = jobs[job_id]

    logfile = applog.build_file(job_id, job["title"])
    job["logfile"] = str(logfile)

    def log(msg):
        job["log"].append(msg.strip())
        try:
            with open(logfile, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%H:%M:%S')}  {msg.strip()}\n")
        except OSError:
            pass

    def progress(frac, label):
        job["progress"], job["label"] = round(frac, 4), label

    prog = pipeline.Progress(progress, job["control"], history=HISTORY)
    job["prog"] = prog

    with build_lock:
        if job["control"].cancelled:
            return
        job["status"] = "running"
        job["started"] = time.time()
        log(f"irlmap {VERSION} (generator {GENERATOR}): {job['req'].title} ({job['req'].mode})")
        try:
            from .. import parallel
            parallel.set_mode(_settings().get("build_speed", "gentle"))
            track_dir, _ = pipeline.build_track(job["req"], ac.tracks_dir(), log, prog, job["control"])
            prog.finish()
            job.update(status="done", track=track_dir.name, progress=1.0, label="Done")
        except pipeline.Cancelled:
            job.update(status="cancelled", label="Cancelled")
            log("Build cancelled")
        except Exception as exc:
            job.update(status="error", error=str(exc), trace=traceback.format_exc())
            log(f"Error: {exc}")
            log(job["trace"])
        except BaseException as exc:       # MemoryError is an Exception; this is SystemExit/KeyboardInterrupt
            job.update(status="error", error=f"Build stopped ({type(exc).__name__})")
            log(f"Build stopped: {type(exc).__name__}")
            raise
        finally:
            job["finished"] = time.time()


@atexit.register
def _log_interrupted():
    """A build cut off by closing the launcher (or a crash of the process) used to end its log mid-way
    without a word: say so in its log file."""
    for job in list(jobs.values()):
        if job.get("status") == "running" and job.get("logfile"):
            try:
                with open(job["logfile"], "a", encoding="utf-8") as f:
                    f.write(f"{time.strftime('%H:%M:%S')}  Build interrupted: the launcher was closed during the build\n")
            except OSError:
                pass


def _start(d: dict) -> str:
    req = _request(d)
    job_id = uuid.uuid4().hex[:8]
    jobs[job_id] = {"id": job_id, "status": "queued", "progress": 0.0, "label": "Waiting for the current build",
                    "log": [], "title": req.title, "track": None, "params": d, "req": req,
                    "control": pipeline.Control(), "created": time.time()}
    threading.Thread(target=_run, args=(job_id,), daemon=True).start()
    return job_id


def _public(job: dict, log_lines=60) -> dict:
    out = {k: v for k, v in job.items() if k not in ("trace", "req", "control", "logfile", "prog")}
    out["paused"] = job["control"].paused
    out["eta"] = None
    if job["status"] == "running" and job.get("prog") is not None:
        out["progress"], out["eta"] = job["prog"].snapshot()
    out["log"] = job["log"][-log_lines:]
    end = job.get("finished") or time.time()
    out["elapsed"] = end - job["started"] if job.get("started") else 0
    return out


@app.post("/api/build")
def api_build():
    return jsonify({"id": _start(request.get_json(force=True))})


@app.get("/api/job/<job_id>")
def api_job(job_id):
    return jsonify(_public(jobs.get(job_id) or abort(404)))


@app.get("/api/jobs")
def api_jobs():
    keep = [j for j in sorted(jobs.values(), key=lambda j: j["created"])
            if j["status"] != "cancelled" or time.time() - j.get("finished", 0) < 20]
    return jsonify([_public(j, 8) for j in keep])


@app.post("/api/job/<job_id>/<action>")
def api_job_action(job_id, action):
    job = jobs.get(job_id) or abort(404)
    ctl = job["control"]
    if action == "pause":
        ctl.pause()
    elif action == "resume":
        ctl.resume()
    elif action == "cancel":
        ctl.cancel()
        if job["status"] == "queued":
            job.update(status="cancelled", label="Cancelled", finished=time.time())
    elif action == "edit":
        d = {**job["params"], **request.get_json(force=True)}
        if job["status"] == "queued":
            req = _request(d)
            job.update(params=d, req=req, title=req.title)
            return jsonify({"id": job_id})
        ctl.cancel()
        return jsonify({"id": _start(d)})
    elif action == "dismiss":
        if job["status"] in ("queued", "running"):
            abort(409)
        jobs.pop(job_id, None)
    else:
        abort(404)
    return jsonify({"id": job_id})


@app.get("/api/jobs/active")
def api_active():
    for j in jobs.values():
        if j["status"] in ("queued", "running"):
            return jsonify({"id": j["id"]})
    return jsonify({})


# -- window --------------------------------------------------------------------------
MIN_SIZE = (760, 540)   # logical pixels; the layout switches to an icon sidebar below 1000 px


class WindowApi:
    """Buttons of the frameless launcher window, called from JavaScript (window.pywebview.api)."""

    def __init__(self):
        self._window = None   # underscore: pywebview does not expose it to JavaScript
        self._maximized = False

    def minimize(self):
        self._window.minimize()

    def pick_ac(self):
        """File dialog for acs.exe when Assetto Corsa was not found by itself. Returns the path or ""."""
        import webview
        start = str(ac.ac_root() or r"C:\Program Files (x86)\Steam\steamapps\common")
        try:
            r = self._window.create_file_dialog(webview.OPEN_DIALOG, directory=start,
                                                file_types=("Assetto Corsa (acs.exe)", "Programs (*.exe)"))
        except Exception:   # older pywebview: no file_types or another signature
            r = self._window.create_file_dialog(webview.OPEN_DIALOG, directory=start)
        return str(r[0]) if r else ""

    def _hwnd(self):
        try:
            return int(self._window.native.Handle.ToInt64())   # the WinForms form of this window
        except Exception:
            return 0

    def toggle_maximize(self):
        """Fill the WORK AREA of the window's monitor (a frameless form maximised by Windows covers the
        taskbar), and back to the size it had before."""
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        hwnd = self._hwnd()
        if not hwnd:   # (not on Windows Forms: let pywebview do it)
            (self._window.restore if self._maximized else self._window.maximize)()
            self._maximized = not self._maximized
            return self._maximized
        if self._maximized:
            if not self.is_maximized():   # moved by hand since: just forget the old size
                self._maximized = False
                return False
            x, y, w, h = self._restore_rect
            u.SetWindowPos(hwnd, None, x, y, w, h, 0x0004 | 0x0010)
            self._maximized = False
            return False

        class MONITORINFO(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                        ("dwFlags", wintypes.DWORD)]
        r = wintypes.RECT()
        u.GetWindowRect(hwnd, ctypes.byref(r))
        self._restore_rect = (r.left, r.top, r.right - r.left, r.bottom - r.top)
        u.MonitorFromWindow.restype = wintypes.HMONITOR
        mon = u.MonitorFromWindow(wintypes.HWND(hwnd), 2)   # MONITOR_DEFAULTTONEAREST
        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(MONITORINFO)
        if not mon or not u.GetMonitorInfoW(mon, ctypes.byref(mi)):
            return False
        w = mi.rcWork
        self._work = (w.left, w.top, w.right - w.left, w.bottom - w.top)
        u.SetWindowPos(hwnd, None, *self._work, 0x0004 | 0x0010)
        self._maximized = True
        return True

    def is_maximized(self):
        """True while the window still fills the work area it was maximised to."""
        import ctypes
        from ctypes import wintypes
        hwnd = self._hwnd()
        if not (self._maximized and hwnd):
            return bool(self._maximized and not hwnd)
        r = wintypes.RECT()
        ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(r))
        still = (r.left, r.top, r.right - r.left, r.bottom - r.top) == getattr(self, "_work", None)
        if not still:
            self._maximized = False
        return still

    def close(self):
        self._window.destroy()

    def begin_resize(self, edge):
        """Resize the frameless window from an edge grip ('n', 'se', ...). Windows has no resize border
        on a frameless form, so follow the mouse with SetWindowPos until the left button is released."""
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        try:
            hwnd = int(self._window.native.Handle.ToInt64())   # the WinForms form of this window
        except Exception:
            return
        r, p = wintypes.RECT(), wintypes.POINT()
        if not hwnd or not u.GetWindowRect(hwnd, ctypes.byref(r)) or not u.GetCursorPos(ctypes.byref(p)):
            return
        scale = (u.GetDpiForWindow(hwnd) or 96) / 96
        min_w, min_h = int(MIN_SIZE[0] * scale), int(MIN_SIZE[1] * scale)
        x0, y0, x1, y1, mx, my = r.left, r.top, r.right, r.bottom, p.x, p.y

        def follow():
            last = None
            while u.GetAsyncKeyState(0x01) & 0x8000:
                u.GetCursorPos(ctypes.byref(p))
                dx, dy = p.x - mx, p.y - my
                left, top, right, bottom = x0, y0, x1, y1
                if "w" in edge:
                    left = min(x0 + dx, x1 - min_w)
                if "e" in edge:
                    right = max(x1 + dx, x0 + min_w)
                if "n" in edge:
                    top = min(y0 + dy, y1 - min_h)
                if "s" in edge:
                    bottom = max(y1 + dy, y0 + min_h)
                rect = (left, top, right - left, bottom - top)
                if rect != last:
                    u.SetWindowPos(hwnd, None, *rect, 0x0004 | 0x0010)   # NOZORDER | NOACTIVATE
                    last = rect
                time.sleep(1 / 120)
        threading.Thread(target=follow, daemon=True).start()


def start_menu_shortcut(exe: Path | None = None, folder: Path | None = None) -> Path | None:
    """Start menu entry for irlmap.exe, so Windows search finds it. Only for the built exe; rewritten
    when the exe was moved. Returns the shortcut path when it was (re)written."""
    if exe is None:
        if not getattr(sys, "frozen", False):
            return None
        exe = Path(sys.executable)
    stamp = (folder or Path(DATA_ROOT)) / ".startmenu"   # what the shortcut points to (a .lnk is binary)
    folder = folder or Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    if not folder.parent.exists():
        return None
    lnk = folder / "irlmap.lnk"
    if lnk.exists() and stamp.exists() and stamp.read_text(encoding="utf-8").strip() == str(exe):
        return None
    folder.mkdir(parents=True, exist_ok=True)
    q = lambda s: str(s).replace("'", "''")   # noqa: E731  (PowerShell single quotes)
    script = (f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{q(lnk)}');"
              f"$s.TargetPath='{q(exe)}';$s.WorkingDirectory='{q(exe.parent)}';"
              f"$s.IconLocation='{q(exe)},0';$s.Description='irlmap: Swiss roads for Assetto Corsa';$s.Save()")
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], check=True, timeout=30,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), capture_output=True)
    stamp.write_text(str(exe), encoding="utf-8")
    applog.log.info("Start menu shortcut written: %s", lnk)
    return lnk


def _theme_background() -> str:
    """Window and WebView2 background in the page's own colour (--bg in app.css), so the strip that
    a resize uncovers before the page has re-rendered is not a white flash in dark mode."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
            light = winreg.QueryValueEx(k, "AppsUseLightTheme")[0]
    except OSError:
        light = 1
    return "#F5F5F7" if light else "#000000"


def _centred(width, height):
    """Window size and position centred in the primary screen's work area (it opened at the top left).
    pywebview takes logical pixels: the work area is divided by the system DPI scale."""
    try:
        import ctypes
        from ctypes import wintypes
        rc = wintypes.RECT()
        ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rc), 0)    # SPI_GETWORKAREA
        try:
            scale = ctypes.windll.user32.GetDpiForSystem() / 96.0
        except AttributeError:
            scale = 1.0
        ww, wh = (rc.right - rc.left) / scale, (rc.bottom - rc.top) / scale
        w = int(min(width, ww * 0.9))
        h = int(min(height, wh * 0.9))
        return w, h, int(rc.left / scale + (ww - w) / 2), int(rc.top / scale + (wh - h) / 2)
    except Exception:
        return width, height, None, None


def _native_window(url) -> bool:
    """Frameless native window (pywebview on WebView2). False if that is not available."""
    try:
        import webview
    except ImportError:
        return False
    api = WindowApi()
    w, h, x, y = _centred(1440, 900)
    api._window = webview.create_window("irlmap", url, width=w, height=h, x=x, y=y, min_size=MIN_SIZE,
                                        frameless=True, easy_drag=False, js_api=api,
                                        background_color=_theme_background())
    icon = STATIC / "icon.ico"
    try:
        webview.start(gui="edgechromium", icon=str(icon) if icon.exists() else None)
    except Exception:
        return False
    return True


def _open_app_window(url):
    """Fallback: a chromeless app window in any Chromium browser, else the default browser."""
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    candidates = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
                  Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
                  Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
                  local / "Google" / "Chrome" / "Application" / "chrome.exe",
                  Path(r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe"),
                  local / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe"]
    for exe in candidates:
        if exe.exists():
            subprocess.Popen([str(exe), f"--app={url}", "--window-size=1440,900"])
            return
    webbrowser.open(url)


def serve(port: int = 8765, app_window: bool = True, open_window: bool = True):
    url = f"http://127.0.0.1:{port}/"
    applog.setup()
    applog.log.info("irlmap %s (generator %s) starting at %s", VERSION, GENERATOR, url)

    def warm():
        # in the background: the window shows at once, the car list is ready when it is needed
        global _cars_cache
        try:
            ac.install_apps()
        except OSError:
            pass
        try:
            _cars_cache = ac.cars(include_locked=True)
        except Exception as exc:
            applog.log.error("Reading the cars failed: %s", exc)
        try:
            start_menu_shortcut()
        except Exception as exc:
            applog.log.warning("Start menu shortcut: %s", exc)
    threading.Thread(target=warm, daemon=True).start()
    run = lambda: app.run(host="127.0.0.1", port=port, debug=False, threaded=True)  # noqa: E731
    if not open_window:
        run()
        return
    if app_window:
        threading.Thread(target=run, daemon=True).start()
        time.sleep(0.5)
        if _native_window(url):
            return   # window closed: quit
        _open_app_window(url)
        threading.Event().wait()
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    run()
