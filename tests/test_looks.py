"""Launcher looks (2.7.1): Classic / Telemetry (4b) / Liquid Glass (5b), the road profile behind the
Telemetry charts, and the page wiring of the satellite 3D map."""
import json
from pathlib import Path

from irlmap.web import app as A

STATIC = Path(A.__file__).resolve().parent / "static"


def test_look_setting_default_and_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "SETTINGS", tmp_path / "settings.json")
    with A.app.test_client() as c:
        assert c.get("/api/settings").get_json()["look"] == "classic"
        for look in ("telemetry", "glass", "classic"):
            assert c.post("/api/settings", json={"look": look}).get_json()["look"] == look
        assert c.post("/api/settings", json={"look": "neon"}).status_code == 400


def _road_track(tmp_path, pts):
    d = tmp_path / "irl_t"
    (d / "data").mkdir(parents=True)
    (d / "data" / "irlmap_road.json").write_text(json.dumps({"frame": [0, 0], "step": 4.0, "pts": pts}))
    return d


def test_road_profile_length_climb_curvature(tmp_path):
    # 400 m straight climbing 20 m, then a 90 degree left bend of radius 40 m on the flat
    import math
    pts = [[0.0, 500.0 + i * 0.2, -4.0 * i] for i in range(101)]
    for k in range(1, 16):
        a = k * (math.pi / 2) / 15
        pts.append([-40 + 40 * math.cos(a), 520.0, -400 - 40 * math.sin(a)])
    p = A.road_profile(_road_track(tmp_path, pts))
    assert abs(p["length_m"] - (400 + 40 * math.pi / 2)) < 3
    assert 18 <= p["climb_m"] <= 21
    assert p["min_m"] == 500 and p["max_m"] == 520
    assert max(p["grade"][:80]) == 5.0                          # 0.2 m per 4 m
    assert 0.018 < max(p["curv"]) < 0.035                       # 1/40 m in the bend
    assert len(p["s"]) == len(p["z"]) == len(p["grade"]) == len(p["curv"])


def test_road_profile_missing_or_broken(tmp_path):
    assert A.road_profile(tmp_path) is None
    d = _road_track(tmp_path, [[0, 0, 0]])
    assert A.road_profile(d) is None


def test_looks_are_wired_into_the_page():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for needle in ('id="lookMap"', 'id="heroMapSlot"', 'id="lookStats"', 'id="teleCharts"', "/static/looks.css", "/static/looks.js"):
        assert needle in html
    js = (STATIC / "looks.js").read_text(encoding="utf-8")
    assert "ch.swisstopo.swissimage" in js and "raster-dem" in js and "freezeElevation: true" in js
    assert "/profile" in js
    css = (STATIC / "looks.css").read_text(encoding="utf-8")
    assert '[data-look="telemetry"]' in css and '[data-look="glass"]' in css
    settings = (STATIC / "settings.js").read_text(encoding="utf-8")
    assert '"Liquid Glass"' in settings and 'setPref("look"' in settings


def test_no_car_animation_on_drive_or_in_the_preview():
    # (2.9.1: users found the driving car looked bad; Drive starts AC without an intro, the 3D preview flies
    # along the road without a car)
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert 'new CustomEvent("irlmap:drive"' not in app
    assert "window.chaseCar(map3d)" not in app


def test_glass_panel_fits_without_a_tiny_scroll():
    js = (STATIC / "looks.js").read_text(encoding="utf-8")
    css = (STATIC / "looks.css").read_text(encoding="utf-8")
    assert "function fitDetail" in js and '.detail-body.tight' in css and '.detail-body.scrolls' in css


def test_ingame_settings_are_taken_over(tmp_path, monkeypatch):
    import json as _json
    from irlmap.web import app as A
    root = tmp_path / "ac"
    live = root / "apps" / "lua" / "irlmap_options"
    live.mkdir(parents=True)
    (live / "live.json").write_text(_json.dumps({"hud": {"timer": {"auto_reset": False, "refuel": False, "x": 1},
                                                         "speedo": {"style": "digital", "scale": 1.5}}}))
    settings = tmp_path / "settings.json"
    settings.write_text(_json.dumps({"theme": "dark"}))
    monkeypatch.setattr(A, "SETTINGS", settings)
    monkeypatch.setattr(A.ac, "ac_root", lambda: root)
    p = A._prefs()
    assert p["hud"]["timer"]["auto_reset"] is False and p["hud"]["timer"]["refuel"] is False
    assert p["hud"]["speedo"]["style"] == "digital" and p["hud"]["speedo"]["scale"] == 1.5
    assert "x" not in p["hud"]["timer"] and p["theme"] == "dark"
    assert not (live / "live.json").exists()                     # taken over once


def test_reset_rules_in_the_hud():
    hud = (Path(__file__).resolve().parents[1] / "irlmap" / "acapp" / "irlmap_hud" / "irlmap_hud.lua").read_text(encoding="utf-8")
    assert "physics.setCarPosition(0, pos, -dir)" in hud            # AC takes the back direction
    assert "cooldown = 8" in hud and "rearm = 50" in hud and "engageGear" in hud
    assert "crash.offroad" not in hud                                # being off the road alone never resets


def test_look_map_waits_until_its_box_is_shown():
    # A MapLibre map made while its box had no size (look switched on the Settings page) stayed black for good
    js = (Path(__file__).resolve().parents[1] / "irlmap" / "web" / "static" / "looks.js").read_text(encoding="utf-8")
    assert "ResizeObserver" in js and "if (!box.clientWidth || !box.clientHeight) return;" in js
    assert "LOOK.map.remove(); LOOK.map = null; lookPlace();" in js   # a broken map is made again
