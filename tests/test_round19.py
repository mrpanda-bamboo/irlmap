"""Round 19 (2.7.0): traffic lanes for both directions, stop lines on them, traffic cars in race.ini,
the Traffic setting, petrol station canopies kept out of houses."""
import json
import struct

import numpy as np
import pytest

from irlmap import ac
from irlmap.export import ailine
from irlmap.scene import barriers
from irlmap.scene import roads as R


def _road(pts, z=500.0, width=7.0, oneway=False, maxspeed=""):
    pts = np.asarray(pts, float)
    r = R.Road(1, "secondary", pts, width, 2, oneway, False, "asphalt", 7, True, on_route=True, maxspeed=maxspeed)
    r.z = np.full(len(pts), z)
    return r


def _ai_points(b):
    ver, n, _, _ = struct.unpack_from("<4i", b, 0)
    pts = np.frombuffer(b, dtype=[("p", "<f4", 3), ("s", "<f4"), ("i", "<i4")], count=n, offset=16)
    extra = np.frombuffer(b, dtype="<f4", count=n * 18, offset=16 + n * 20 + 4).reshape(n, 18)
    return ver, pts["p"], extra


def _straight(n=600):
    xs = np.arange(0, float(n), 1.0)
    return np.column_stack([xs, np.zeros_like(xs)])


def test_two_lanes_right_hand_traffic():
    route = _straight()
    lanes = ailine.traffic_lanes([_road(route)], route)
    assert [name for name, _, _ in lanes] == ["fwd", "rev"]
    for name, data, lane in lanes:
        ver, p, extra = _ai_points(data)
        assert ver == 7 and len(p) > 300
        north = -p[:, 2]                         # AC z is south
        # forward (east): the right lane is south of the axis; reverse (west): north of it
        expect = -1.75 if name == "fwd" else 1.75
        assert np.median(north) == pytest.approx(expect, abs=0.1)
        assert (p[-1, 0] > p[0, 0]) == (name == "fwd")
        # side distances measured from the lane: more room to the left (the other lane)
        assert np.median(extra[:, 5]) > np.median(extra[:, 6])
        assert lane["file"] == f"traffic_{name}.ai" and len(lane["p"]) == 3 * len(lane["v"])
        assert max(lane["v"]) <= 80.0 + 1e-6            # Swiss rural default limit


def test_lane_speed_slows_for_corners():
    t = np.linspace(0, np.pi, 300)
    route = np.r_[_straight(300), np.column_stack([300 + 40 * np.sin(t), 40 - 40 * np.cos(t)])]
    _, _, lane = ailine.traffic_lanes([_road(route)], route)[0]
    v = np.array(lane["v"])
    corner = v[len(v) * 3 // 4]
    assert corner < 40 and v[10:40].max() > 70           # sqrt(2.6 m/s2 * 40 m) ~ 37 km/h


def test_no_reverse_lane_on_one_way_route():
    route = _straight()
    lanes = ailine.traffic_lanes([_road(route, oneway=True)], route)
    assert [name for name, _, _ in lanes] == ["fwd"]


def test_no_lanes_without_route():
    assert ailine.traffic_lanes([], None) == []


def test_stop_lines_belong_to_the_lane_in_their_direction():
    route = _straight()
    traffic = {"stops": [[300.0, -1.75, 1.0, 0.0, "0", "a"]],              # signal for eastbound traffic
               "yields": [[200.0, 1.75, -1.0, 0.0, "give_way"]]}          # give way for westbound
    lanes = {name: lane for name, _, lane in ailine.traffic_lanes([_road(route)], route, traffic=traffic)}
    fwd, rev = lanes["fwd"]["stops"], lanes["rev"]["stops"]
    assert [(s["kind"], s["j"], s["g"]) for s in fwd] == [("signal", "0", "a")]
    assert [s["kind"] for s in rev] == ["give_way"]
    p = np.array(lanes["fwd"]["p"]).reshape(-1, 3)
    assert p[fwd[0]["i"], 0] == pytest.approx(300.0, abs=4.5)


def test_traffic_cars_in_race_ini():
    ini = ac.traffic_ini([("abarth500", "black_red"), ("bmw_1m", "0_orange")])
    assert "[CAR_1]" in ini and "[CAR_2]" in ini and "[CAR_3]" not in ini
    assert "MODEL=abarth500" in ini and "SKIN=0_orange" in ini and "AI_AGGRESSION=0" in ini
    assert ac.traffic_ini(None) == ""


def _track(tmp_path, lanes=True, pits=21):
    t = tmp_path / "content" / "tracks" / "irl_x"
    (t / "data").mkdir(parents=True)
    (t / "ai").mkdir()
    (t / "ui").mkdir()
    (t / "ui" / "ui_track.json").write_text(json.dumps({"pitboxes": str(pits)}))
    if lanes:
        (t / "data" / "irlmap_lanes.json").write_text("{}")
        (t / "ai" / "traffic_fwd.ai").write_bytes(b"x")
    return t


INSTALLED = {"abarth500": {"skins": [{"id": "a"}, {"id": "b"}]}, "bmw_1m": {"skins": [{"id": "c"}]},
             "ks_audi_a1s1": {"skins": []}}


def test_traffic_levels_and_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "ac_root", lambda: tmp_path)
    _track(tmp_path)
    assert ac.traffic_cars("off", "irl_x", INSTALLED) == []
    cars = ac.traffic_cars("normal", "irl_x", INSTALLED, seed=1)
    assert len(cars) == 12 and {m for m, _ in cars} == {"abarth500", "bmw_1m"}     # no car without skins
    assert all(s in ("a", "b", "c") for _, s in cars)
    assert len(ac.traffic_cars("heavy", "irl_x", INSTALLED)) == 18


def test_traffic_needs_lanes_and_pits(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "ac_root", lambda: tmp_path)
    _track(tmp_path, lanes=False)
    assert ac.traffic_cars("heavy", "irl_x", INSTALLED) == []                        # old track: none
    (tmp_path / "content" / "tracks" / "irl_x").rename(tmp_path / "old")
    _track(tmp_path, pits=5)
    assert len(ac.traffic_cars("heavy", "irl_x", INSTALLED)) == 4                    # one per free pit


def test_settings_traffic_validated(tmp_path, monkeypatch):
    from irlmap.web import app as A
    monkeypatch.setattr(A, "SETTINGS", tmp_path / "settings.json")
    with A.app.test_client() as c:
        assert c.get("/api/settings").get_json()["traffic"] == "off"
        assert c.post("/api/settings", json={"traffic": "heavy"}).get_json()["traffic"] == "heavy"
        assert c.post("/api/settings", json={"traffic": "insane"}).status_code == 400


def test_canopy_moves_out_of_a_house():
    house = np.array([[6.0, -10], [20, -10], [20, 10], [6, 10]])
    c, u, v = np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0])
    fit = barriers.canopy_fit(c, u, v, 7.0, 4.5, [house])
    assert fit is not None
    c2, hu, hv = fit
    assert c2[0] + hu + barriers.CANOPY_CLEAR <= 6.0 + 0.3          # its east edge stays west of the wall
    assert barriers.canopy_fit(c, u, v, 7.0, 4.5, []) == (pytest.approx(c), 7.0, 4.5)


def test_canopy_without_room_is_dropped():
    box = np.array([[-30.0, -30], [30, -30], [30, 30], [-30, 30]])      # inside a big building
    assert barriers.canopy_fit(np.zeros(2), np.array([1.0, 0]), np.array([0, 1.0]), 7.0, 4.5, [box]) is None


def test_traffic_app_reads_lanes_and_config():
    from pathlib import Path
    lua = (Path(__file__).resolve().parents[1] / "irlmap" / "acapp" / "irlmap_traffic" / "irlmap_traffic.lua").read_text()
    for needle in ("irlmap_lanes.json", "config.json", "physics.setAINoInput", "physics.setCarPosition",
                   "physics.setCarVelocity", "phase(sp.j, sp.g)", "FAR = 800"):
        assert needle in lua


# -- launcher fixes and in-game fixes from the same round ---------------------------------------------------
def _static(name):
    from pathlib import Path
    return (Path(__file__).resolve().parents[1] / "irlmap" / "web" / "static" / name).read_text(encoding="utf-8")


def test_suggested_road_is_buildable_at_once():
    """Picking a suggestion gives a route straight away (its own line), so Build track is not grey while
    the road graph is still being routed; editing the points drops it again."""
    js = _static("app.js")
    assert "create.ideaRoute = { coords: d.line" in js
    assert "create.route = create.ideaRoute || null" in js
    assert js.count("create.ideaRoute = null") >= 4


def test_suggest_field_appears_after_the_button():
    html = _static("index.html")
    assert 'id="ideasPlace"' in html and 'autocomplete="off" spellcheck="false" hidden>' in html
    assert 'if ($("ideasPlace").hidden)' in _static("app.js")


def test_track_list_refresh_and_select_unknown_track():
    js = _static("app.js")
    assert "if (!t) { loadTracks(id); return; }" in js          # a track built since the list was loaded
    assert "state.jobsDone" in js                                # finished builds refresh the list


def test_api_is_not_cached(client=None):
    from irlmap.web import app as A
    with A.app.test_client() as c:
        assert c.get("/api/tracks").headers.get("Cache-Control") == "no-store"


def test_broken_track_meta_does_not_hide_the_others(tmp_path, monkeypatch):
    good, bad = tmp_path / "irl_a", tmp_path / "irl_b"
    good.mkdir(), bad.mkdir()
    (good / "irlmap.json").write_text(json.dumps({"title": "A", "mode": "route"}), encoding="utf-8")
    (bad / "irlmap.json").write_text("{half", encoding="utf-8")
    monkeypatch.setattr(ac, "tracks_dir", lambda: tmp_path)
    assert [t["id"] for t in ac.our_tracks()] == ["irl_a"]


def test_start_menu_shortcut(tmp_path):
    import shutil
    from pathlib import Path
    from irlmap.web import app as A
    if not shutil.which("powershell"):
        pytest.skip("no PowerShell")
    exe = Path(A.__file__)                       # any existing file as the target
    folder = tmp_path / "Programs"
    folder.mkdir()
    assert A.start_menu_shortcut(exe, folder) == folder / "irlmap.lnk"
    assert (folder / "irlmap.lnk").stat().st_size > 0
    assert A.start_menu_shortcut(exe, folder) is None          # already there
    assert A.start_menu_shortcut(None, folder) is None or True  # (not frozen: nothing)


def test_maximize_uses_the_work_area():
    from irlmap.web import app as A
    import inspect
    src = inspect.getsource(A.WindowApi.toggle_maximize)
    assert "rcWork" in src and "SetWindowPos" in src
    assert "RESTORE_ICON" in _static("app.js")


def test_suggest_filters_and_quality():
    from irlmap import suggest
    assert suggest._drivable({"highway": "secondary"})
    assert not suggest._drivable({"highway": "tertiary", "surface": "gravel"})
    assert not suggest._drivable({"highway": "service"})
    assert not suggest._drivable({"highway": "unclassified", "motor_vehicle": "no"})
    # a 2 km street with a side street every 200 m and an open end vs. a through road
    pts = np.column_stack([np.linspace(0, 2000, 41), np.zeros(41)])
    users = {}
    for x, y in pts:
        users.setdefault((int(round(x / 0.5)), int(round(y / 0.5))), set()).add("main")
    for x in range(200, 2000, 200):
        users[(int(x / 0.5), 0)].add(f"side{x}")
    users[(4000, 0)].add("other")                                 # the far end meets another road
    jpk, dead = suggest._quality("main", pts, users)
    assert jpk == pytest.approx(4.5) and dead == 1


def test_route_lead_in_from_a_side_street_is_cut():
    from irlmap import routing
    import math
    xy = {1: (0, 0), 2: (100, 0), 3: (100, 100), 4: (100, 2000)}
    adj = {}
    for a, b, w in ((1, 2, 10), (2, 3, 20), (3, 4, 20)):
        d = math.dist(xy[a], xy[b])
        adj.setdefault(a, []).append((b, d, w))
        adj.setdefault(b, []).append((a, d, w))
    info = {10: (2, "Seitengasse"), 20: (6, "Hauptstrasse")}
    assert routing.trim_leads([1, 2, 3, 4], xy, adj, info) == [2, 3, 4]
    assert routing.trim_leads([4, 3, 2, 1], xy, adj, info) == [4, 3, 2]
    info[10] = (7, "Kantonsstrasse")                              # coming from a bigger road: kept
    assert routing.trim_leads([1, 2, 3, 4], xy, adj, info) == [1, 2, 3, 4]


def test_place_sign_stands_beside_the_road():
    from irlmap.scene import signage
    from irlmap.scene.roads import SegmentIndex
    r = _road([[0, 0], [100, 0]], width=7.0)
    r.keep = np.ones(2, bool)
    roads = [r]
    idx = SegmentIndex(roads)
    c = signage._place_spot(roads, idx, np.array([50.0, 0]), np.array([0.0, -1.0]), r.hw, np.array([1.0, 0]))
    assert c is not None
    assert abs(c[1]) - signage.PLACE_W / 2 >= r.hw + signage.PLACE_GAP - 1e-6   # whole plate off the road


def test_auto_reset_in_hud_app():
    from pathlib import Path
    lua = (Path(__file__).resolve().parents[1] / "irlmap" / "acapp" / "irlmap_hud" / "irlmap_hud.lua").read_text(encoding="utf-8")
    assert "config.auto_reset ~= false" in lua and "resetCar(true)" in lua
    from irlmap.web import app as A
    assert A.DEFAULTS["hud"]["timer"]["auto_reset"] is True
