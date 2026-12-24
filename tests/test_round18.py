"""Round 18 (2.6.0): pumps for refuelling, road widths at the course lines, default start line in front
of the spawn, arch models, app install with sub folders, the in-game apps' config keys."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from irlmap import course as C
from irlmap.geo import Frame

ROOT = Path(__file__).resolve().parents[1]
APPS = ROOT / "irlmap" / "acapp"


def _road(n=251, hw=3.5):
    fr = Frame.around(47.04, 9.07)
    route = np.column_stack([np.linspace(0, 1000, n), np.zeros(n)])
    return C.road_data(fr, route, lambda xy: np.full(len(xy), 450.0), lambda xy: np.where(xy[:, 0] < 500, hw, 5.0))


def test_road_data_keeps_half_widths_and_course_carries_them():
    road = _road()
    assert len(road["hw"]) == len(road["pts"])
    c = C.course_between(road, 0, len(road["pts"]) - 1)
    assert c["start_hw"] == pytest.approx(3.5) and c["finish_hw"] == pytest.approx(5.0)
    # without widths (older tracks) the course has none and the HUD uses its default
    road.pop("hw")
    assert "start_hw" not in C.course_between(road, 0, 10)


def test_default_course_starts_in_front_of_the_spawn():
    road = _road()
    c = C.default_course(road)
    assert c["start_index"] == round(C.LEAD / road["step"])
    assert c["start"][0] == pytest.approx(C.LEAD, abs=0.5)
    assert c["finish_index"] == len(road["pts"]) - 1
    assert c["start_dir"][0] > 0.99 and c["finish_dir"][0] > 0.99


def test_reset_course_uses_the_default(tmp_path):
    road = _road()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "irlmap_road.json").write_text(json.dumps(road))
    c = C.reset_course(tmp_path)
    assert c == C.default_course(road)


def test_fuel_pumps_reported(way, region_all):
    from irlmap.scene import barriers
    from irlmap.scene import roads as R
    from irlmap.sources.osm import Area

    class Dem:
        def sample(self, x, y):
            return np.full(np.shape(x), 500.0)
    rs = R.build([way([[0, 0], [100, 0], [200, 0]])], region_all)
    idx = R.profiles(rs, Dem(), log=lambda m: None)
    ring = np.array([[90.0, 12], [106, 12], [106, 22], [90, 22], [90, 12]])
    pumps = []
    barriers.build([], [], rs, idx, lambda x, y: 500.0, log=lambda s: None,
                   areas=[Area(1, {"amenity": "fuel", "building": "roof"}, [ring])], pumps=pumps)
    assert pumps and len(pumps) % 2 == 0           # two pumps per island
    P = np.array(pumps)
    assert (P[:, 0] > 89).all() and (P[:, 0] < 107).all() and (P[:, 1] > 11).all() and (P[:, 1] < 23).all()
    assert np.allclose(P[:, 2], 500.18)


def test_export_writes_fuel_json(tmp_path):
    import types
    from irlmap.export import assetto
    scene = types.SimpleNamespace(pumps=[(10.0, 20.0, 500.0)])
    pumps = getattr(scene, "pumps", None)
    ac_p = assetto.to_ac(np.asarray(pumps, dtype=np.float64))
    assert ac_p.tolist() == [[10.0, 500.0, -20.0]]
    src = (ROOT / "irlmap" / "export" / "assetto.py").read_text(encoding="utf-8")
    assert '"irlmap_fuel.json"' in src and "course_mod.default_course(road)" in src


def test_arch_models_exist_for_every_width():
    from irlmap.export import kn5
    lua = (APPS / "irlmap_hud" / "irlmap_hud.lua").read_text(encoding="utf-8")
    widths = [int(w) for w in re.search(r"ARCH_W = \{([^}]*)\}", lua).group(1).split(",")]
    for kind in ("start", "finish"):
        for w in widths:
            f = APPS / "irlmap_hud" / "arches" / f"{kind}_{w}.kn5"
            assert f.exists(), f
    root = kn5.read(APPS / "irlmap_hud" / "arches" / "start_12.kn5")
    names = []

    def walk(n):
        names.append(n.name)
        for c in n.children:
            walk(c)
    walk(root[-1] if isinstance(root, tuple) else root)
    assert "irlmap_arch_tube" in names and "irlmap_arch_bags" in names     # (round 19: inflatable arch)


def test_arch_banner_text_reads_on_both_faces():
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import make_arch as M
    q = M.Quads()
    q.box(-1, 1, 0, 1, -0.1, 0.1, lambda f: [(1, 1), (0, 1), (0, 0), (1, 0)] if f in ("-z", "+z") else None)
    P, U, N = np.array(q.pos), np.array(q.uv), np.array(q.nrm)
    for face_n, right in (((0, 0, -1), -1.0), ((0, 0, 1), 1.0)):
        sel = np.all(np.isclose(N, face_n), axis=1)
        x, u = P[sel, 0], U[sel, 0]
        # u grows to the viewer's right: -X seen from -Z, +X seen from +Z (AC: forward x up = right)
        assert np.corrcoef(x * right, u)[0, 1] > 0.99


def test_install_apps_copies_sub_folders(tmp_path, monkeypatch):
    from irlmap import ac
    (tmp_path / "acs.exe").write_bytes(b"")
    monkeypatch.setattr(ac, "ac_root", lambda: tmp_path)
    done = ac.install_apps()
    assert "irlmap_hud" in done
    assert (tmp_path / "apps" / "lua" / "irlmap_hud" / "arches" / "finish_10.kn5").exists()
    # files the app wrote itself (statistics) are kept
    stats = tmp_path / "apps" / "lua" / "irlmap_hud" / "stats.json"
    stats.write_text('{"distance": {"x": 5}}')
    ac.install_apps()
    assert stats.read_text() == '{"distance": {"x": 5}}'


def test_apps_read_the_launcher_keys():
    hud = (APPS / "irlmap_hud" / "irlmap_hud.lua").read_text(encoding="utf-8")
    for k in ("watch", "watch_reset", "reset_car"):
        assert k in hud
    assert "stats.json" in hud and "irlmap_fuel.json" in hud and "loadKN5" in hud
    assert "IN_GAME = fullscreenUI" in (APPS / "irlmap_hud" / "manifest.ini").read_text()
    cam = (APPS / "irlmap_freecam" / "irlmap_freecam.lua").read_text(encoding="utf-8")
    assert "lockUserControlsFor" in cam and "lockUserGearboxFor" in cam and "data.key" in cam


def test_worker_count_follows_free_memory(monkeypatch):
    import types
    from irlmap import parallel
    fake = types.SimpleNamespace(virtual_memory=lambda: types.SimpleNamespace(available=10e9),
                                 Process=lambda: None, BELOW_NORMAL_PRIORITY_CLASS=0)
    monkeypatch.setitem(__import__("sys").modules, "psutil", fake)
    monkeypatch.setattr(parallel, "MODE", "full")
    assert parallel.workers() == min(parallel.WORKERS, 2)          # (10 - 6) GB / 1.6 GB
    fake.virtual_memory = lambda: types.SimpleNamespace(available=1e9)
    assert parallel.workers() == 1
    fake.virtual_memory = lambda: types.SimpleNamespace(available=1e12)
    assert parallel.workers() == parallel.WORKERS
    monkeypatch.setattr(parallel, "MODE", "gentle")
    assert parallel.workers() == max(1, min(parallel.WORKERS, (__import__("os").cpu_count() or 2) // 2))


def test_rebuild_keeps_custom_course(tmp_path):
    import json
    from irlmap import course
    from irlmap.geo import Frame
    pts = [[float(x), 400.0, 0.0] for x in range(0, 1000, 2)]
    road = {"frame": [2700000.0, 1200000.0], "step": 2.0, "pts": pts}
    for d in ("old", "new"):
        (tmp_path / d / "data").mkdir(parents=True)
        (tmp_path / d / "data" / "irlmap_road.json").write_text(json.dumps(road))
    c = course.course_between(road, 100, 300); c["custom"] = True
    (tmp_path / "old" / "data" / "irlmap_course.json").write_text(json.dumps(c))
    out = course.carry_custom(tmp_path / "old", tmp_path / "new")
    assert out and abs(out["start_index"] - 100) <= 1 and abs(out["finish_index"] - 300) <= 1
    assert course.carry_custom(tmp_path / "new", tmp_path / "old")["custom"]


def test_ingame_traffic_choice_reaches_launcher(tmp_path, monkeypatch):
    import json
    from irlmap.web import app as A
    root = tmp_path / "ac"
    live = root / "apps" / "lua" / "irlmap_options"
    live.mkdir(parents=True)
    (live / "live.json").write_text(json.dumps({"hud": {"timer": {"auto_reset": False}}, "traffic": "heavy"}))
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"traffic": "off"}))
    monkeypatch.setattr(A.ac, "ac_root", lambda: root)
    monkeypatch.setattr(A, "SETTINGS", settings)
    A._merge_live()
    s = json.loads(settings.read_text())
    assert s["traffic"] == "heavy" and s["hud"]["timer"]["auto_reset"] is False
    assert not (live / "live.json").exists()


def test_steam_must_be_signed_in(monkeypatch):
    from irlmap import ac
    monkeypatch.setattr(ac, "steam_signed_in", lambda: False)
    monkeypatch.setattr(ac, "_process_running", lambda name: True)
    assert ac.ensure_steam(wait=0.6) is False
    monkeypatch.setattr(ac, "steam_signed_in", lambda: True)
    import time
    monkeypatch.setattr(time, "sleep", lambda s: None)
    assert ac.ensure_steam(wait=0.6) is True


def test_window_is_centred():
    from irlmap.web import app as A
    w, h, x, y = A._centred(1440, 900)
    assert w > 0 and h > 0 and (x is None or x >= 0) and (y is None or y >= 0)
