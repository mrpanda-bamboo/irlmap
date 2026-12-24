"""Launcher backend (Flask): settings, job queue, safety of file endpoints. AC is faked."""
import json
import time
from pathlib import Path

import pytest

from irlmap import ac, pipeline
from irlmap.web import app as A


@pytest.fixture
def client(tmp_path, monkeypatch):
    tracks = tmp_path / "tracks"
    (tracks / "irl_demo" / "ui").mkdir(parents=True)
    (tracks / "irl_demo" / "irlmap.json").write_text(json.dumps({"title": "Demo", "request": {}}))
    (tracks / "irl_demo" / "ui" / "preview.png").write_bytes(b"\x89PNG fake")
    (tracks / "ks_vallelunga").mkdir()                     # a Kunos track: never ours to delete
    monkeypatch.setattr(A, "SETTINGS", tmp_path / "settings.json")
    monkeypatch.setattr(A, "HISTORY", tmp_path / "build_times.json")
    monkeypatch.setattr(A.stats, "FILE", tmp_path / "stats.json")
    monkeypatch.setattr(ac, "tracks_dir", lambda: tracks)
    monkeypatch.setattr(ac, "cfg_dir", lambda: tmp_path / "cfg")
    monkeypatch.setattr(ac, "vr_mode", lambda: "off")
    monkeypatch.setattr(ac, "is_running", lambda: False)
    A.jobs.clear()
    A.app.config["TESTING"] = True
    with A.app.test_client() as c:
        c.tracks = tracks
        yield c


def test_index_and_static(client):
    assert client.get("/").status_code == 200
    for f in ("app.js", "app.css", "settings.js", "index.html"):
        assert client.get(f"/static/{f}").status_code == 200, f


def test_static_no_traversal(client):
    assert client.get("/static/../app.py").status_code == 404
    assert client.get("/static/%2e%2e/app.py").status_code == 404


def test_settings_defaults_and_save(client):
    s = client.get("/api/settings").get_json()
    assert s["corridor"] == 250 and s["hud"]["speedo"]["style"] == "dial"
    r = client.post("/api/settings", json={"nation": "che", "driver": "  "})
    assert r.get_json()["nation"] == "CHE" and r.get_json()["driver"] == "Driver"
    assert client.post("/api/settings", json={"evil": 1}).status_code == 400


def test_settings_nested_hud_merge(client):
    client.post("/api/settings", json={"hud": {"speedo": {"style": "digital"}}})
    hud = client.get("/api/settings").get_json()["hud"]
    assert hud["speedo"]["style"] == "digital" and hud["speedo"]["rpm"] is True   # other keys kept


def test_settings_reset_keeps_car(client):
    client.post("/api/settings", json={"car": "ks_toyota_gt86", "theme": "dark"})
    s = client.post("/api/settings/reset", json={}).get_json()
    assert s["car"] == "ks_toyota_gt86" and s["theme"] == "system"


def test_track_image_and_meta(client):
    assert client.get("/api/tracks/irl_demo/preview.png").status_code == 200
    assert client.get("/api/tracks/irl_demo/secret.png").status_code == 404
    assert client.get("/api/tracks/irl_demo/meta").get_json()["title"] == "Demo"


def test_delete_only_own_tracks(client):
    assert client.delete("/api/tracks/ks_vallelunga").status_code == 404
    assert (client.tracks / "ks_vallelunga").exists()
    assert client.delete("/api/tracks/..").status_code == 404
    assert client.delete("/api/tracks/irl_demo").status_code == 200
    assert not (client.tracks / "irl_demo").exists()


def test_rebuild_without_request_is_409(client):
    assert client.post("/api/tracks/irl_demo/rebuild", json={}).status_code == 409


def test_open_only_store_links(client, monkeypatch):
    opened = []
    monkeypatch.setattr(A.webbrowser, "open", opened.append)
    assert client.post("/api/open", json={"url": "https://evil.example"}).status_code == 400
    assert client.post("/api/open", json={"url": "https://store.steampowered.com/app/244210"}).status_code == 200
    assert opened == ["https://store.steampowered.com/app/244210"]


def test_footprint_capped(client):
    r = client.get("/api/footprint?lat=47.04&lon=9.07&size=99999").get_json()
    assert r["tiles"] == (pipeline.MAX_AREA_M // 128) ** 2


def test_suggest_outside_switzerland(client):
    assert client.get("/api/suggest?lat=48.8&lon=2.3").status_code == 400


def test_launch_refused_while_running(client, monkeypatch):
    monkeypatch.setattr(ac, "is_running", lambda: True)
    r = client.post("/api/launch", json={"track": "irl_demo", "car": "x", "skin": "y"})
    assert r.status_code == 409


# -- build queue -------------------------------------------------------------------------
def _fake_build(monkeypatch, seconds=0.3, fail=False):
    def build_track(req, tracks_dir, log, progress, control):
        for i in range(10):
            control.check()
            progress("dem", i / 10, "step")
            time.sleep(seconds / 10)
        if fail:
            raise RuntimeError("boom")
        d = Path(tracks_dir) / pipeline.slugify(req.title)
        d.mkdir(exist_ok=True)
        return d, None
    monkeypatch.setattr(pipeline, "build_track", build_track)
    monkeypatch.setattr(A.applog, "build_file", lambda jid, t: Path(A.SETTINGS).with_name(f"{jid}.log"))


def _wait(client, jid, status, timeout=5):
    t = time.time()
    while time.time() - t < timeout:
        j = client.get(f"/api/job/{jid}").get_json()
        if j["status"] == status:
            return j
        time.sleep(0.02)
    raise AssertionError(f"job {jid} is {j['status']}, wanted {status}")


AREA = {"mode": "area", "title": "Glarus", "center": [47.04, 9.07], "size": 1024}


def test_job_runs_to_done(client, monkeypatch):
    _fake_build(monkeypatch)
    jid = client.post("/api/build", json=AREA).get_json()["id"]
    j = _wait(client, jid, "done")
    assert j["track"] == "irl_glarus" and j["progress"] == 1.0


def test_jobs_run_one_after_another(client, monkeypatch):
    _fake_build(monkeypatch, 0.4)
    a = client.post("/api/build", json=AREA).get_json()["id"]
    b = client.post("/api/build", json={**AREA, "title": "B"}).get_json()["id"]
    time.sleep(0.15)
    states = {client.get(f"/api/job/{x}").get_json()["status"] for x in (a, b)}
    assert states == {"running", "queued"}
    _wait(client, a, "done"), _wait(client, b, "done")


def test_cancel_and_pause(client, monkeypatch):
    _fake_build(monkeypatch, 2.0)
    jid = client.post("/api/build", json=AREA).get_json()["id"]
    _wait(client, jid, "running")
    client.post(f"/api/job/{jid}/pause", json={})
    p = client.get(f"/api/job/{jid}").get_json()["progress"]
    time.sleep(0.4)
    assert client.get(f"/api/job/{jid}").get_json()["progress"] == p      # nothing happens while paused
    client.post(f"/api/job/{jid}/cancel", json={})
    client.post(f"/api/job/{jid}/resume", json={})
    _wait(client, jid, "cancelled")


def test_failed_build_reports_error(client, monkeypatch):
    _fake_build(monkeypatch, fail=True)
    jid = client.post("/api/build", json=AREA).get_json()["id"]
    j = _wait(client, jid, "error")
    assert "boom" in j["error"] and "trace" not in j


def test_dismiss_running_refused(client, monkeypatch):
    _fake_build(monkeypatch, 1.0)
    jid = client.post("/api/build", json=AREA).get_json()["id"]
    _wait(client, jid, "running")
    assert client.post(f"/api/job/{jid}/dismiss", json={}).status_code == 409
    client.post(f"/api/job/{jid}/cancel", json={})


def test_corridor_is_bounded():
    req = A._request({"mode": "route", "waypoints": [[47, 9], [47.1, 9.1]], "corridor": 50000})
    assert req.corridor_m <= 1000


def test_rejects_cross_site_post(client, monkeypatch):
    _fake_build(monkeypatch)
    r = client.post("/api/build", data=json.dumps(AREA), content_type="text/plain",
                    headers={"Origin": "https://evil.example"})
    assert r.status_code in (400, 403)


@pytest.mark.parametrize("title,slug", [("Glarus – Netstal", "irl_glarus_netstal"), ("Zürich West", "irl_zurich_west")])
def test_slugify(title, slug):
    assert pipeline.slugify(title) == slug


def test_slugify_non_latin():
    assert pipeline.slugify("!!!") not in ("irl_", "irl")


def test_frontend_js_syntax():
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    static = Path(A.__file__).resolve().parent / "static"
    for f in ("app.js", "settings.js"):
        r = subprocess.run([node, "--check", str(static / f)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


def test_index_references_existing_scripts():
    import re
    static = Path(A.__file__).resolve().parent / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    for ref in re.findall(r'(?:src|href)="/static/([^"?#]+)"', html):
        if ref.endswith((".js", ".css")):
            assert (static / ref).exists(), ref


def test_foreign_origin_refused(client):
    r = client.post("/api/settings", json={"theme": "dark"}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    r = client.post("/api/settings", json={"theme": "dark"}, headers={"Origin": "http://127.0.0.1:8765"})
    assert r.status_code == 200
    assert client.delete("/api/tracks/irl_demo", headers={"Origin": "https://evil.example"}).status_code == 403


def test_area_size_bounded():
    req = A._request({"mode": "area", "center": [47, 9], "size": 10})
    assert req.size_m == 512


def test_settings_controls_vr_and_old_keys(client):
    A.SETTINGS.write_text(json.dumps({"keyboard": True, "vr": True}))      # written by 2.4
    s = client.get("/api/settings").get_json()
    assert s["input"] == "keyboard" and s["vr"] == "oculus" and s["keys"]["GAS"] == 0x57
    r = client.post("/api/settings", json={"vr": "openvr", "input": "gamepad", "keys": {"GAS": 0x26, "EVIL": 3}})
    assert r.status_code == 200
    s = r.get_json()
    assert s["vr"] == "openvr" and s["input"] == "gamepad" and s["keys"]["GAS"] == 0x26 and "EVIL" not in s["keys"]
    assert client.post("/api/settings", json={"vr": "quest9"}).status_code == 400
    assert client.post("/api/settings", json={"ac_path": "/nowhere/acs.exe"}).status_code == 400


def test_ac_path_override(client, tmp_path):
    root = tmp_path / "AC"
    root.mkdir()
    (root / "acs.exe").write_bytes(b"MZ")
    try:
        r = client.post("/api/settings", json={"ac_path": str(root / "acs.exe")})
        assert r.status_code == 200 and r.get_json()["ac_found"] == str(root)
        assert ac.ac_root() == root
    finally:
        ac.ROOT_OVERRIDE = None


def test_job_reports_eta(client, monkeypatch):
    _fake_build(monkeypatch, seconds=1.0)
    jid = client.post("/api/build", json=AREA).get_json()["id"]
    t = time.time()
    while time.time() - t < 3:
        j = client.get(f"/api/job/{jid}").get_json()
        if j["status"] == "running" and j["progress"] > 0:
            assert j["eta"] is not None and j["eta"] > 0
            break
        time.sleep(0.05)
    _wait(client, jid, "done")
    assert A.HISTORY.exists()


def test_stats_summary(client):
    A.stats.record("irl_demo", "ks_toyota_gt86", 1000, 600)
    A.stats.record("irl_demo", "ks_toyota_gt86", 2000, 300)
    s = client.get("/api/stats").get_json()
    assert s["drives"] == 2 and s["seconds"] == 900 and s["tracks"][0]["title"] == "Demo"


def test_course_pick_on_map(client):
    from irlmap import course as C
    from irlmap.geo import Frame
    import numpy as np
    fr = Frame.around(47.04, 9.07)
    route = np.column_stack([np.linspace(0, 1000, 50), np.zeros(50)])
    road = C.road_data(fr, route, lambda xy: np.full(len(xy), 450.0))
    d = client.tracks / "irl_demo" / "data"
    d.mkdir()
    (d / "irlmap_road.json").write_text(json.dumps(road))
    lat0, lon0 = fr.to_wgs84(100.0, 3.0)
    lat1, lon1 = fr.to_wgs84(800.0, -2.0)
    r = client.post("/api/tracks/irl_demo/course", json={"start": [float(lat0), float(lon0)], "finish": [float(lat1), float(lon1)]})
    assert r.status_code == 200, r.get_json()
    c = r.get_json()
    assert abs(c["length"] - 700) < 8 and c["start_dir"][0] > 0.99 and abs(c["start"][0] - 100) < 4
    # backwards works too, too short is refused, off the road is refused
    r = client.post("/api/tracks/irl_demo/course", json={"start": [float(lat1), float(lon1)], "finish": [float(lat0), float(lon0)]})
    assert r.get_json()["start_dir"][0] < -0.99
    lat2, lon2 = fr.to_wgs84(150.0, 0.0)
    assert client.post("/api/tracks/irl_demo/course", json={"start": [float(lat0), float(lon0)], "finish": [float(lat2), float(lon2)]}).status_code == 400
    lat3, lon3 = fr.to_wgs84(500.0, 400.0)
    assert client.post("/api/tracks/irl_demo/course", json={"start": [float(lat0), float(lon0)], "finish": [float(lat3), float(lon3)]}).status_code == 400
    # reset = the whole route, the start line course.LEAD m after the spawn
    assert client.post("/api/tracks/irl_demo/course", json={"reset": True}).get_json()["length"] > 1000 - C.LEAD - 4
