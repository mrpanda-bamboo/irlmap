"""AC config editing, routing, OSM parsing, mesh helpers, versions, Rust kernels vs numpy."""
import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from irlmap import gamecfg, mesh, routing, version
from irlmap.sources import osm

INI = "; video\r\n[VIDEO]\r\nFPS_CAP_MS=0 ; comment\r\nVSYNC=1\r\n\r\n[POST_PROCESS]\r\nENABLED=1\r\nFILTER=default\r\n"


# -- gamecfg ---------------------------------------------------------------------------------
def test_ini_read_write_keeps_formatting():
    assert gamecfg.read_value(INI, "VIDEO", "VSYNC") == "1"
    out = gamecfg.write_value(INI, "VIDEO", "FPS_CAP_MS", "8.33")
    assert "FPS_CAP_MS=8.33 ; comment\r\n" in out and out.count("\r\n") == INI.count("\r\n")
    assert gamecfg.read_value(out, "POST_PROCESS", "FILTER") == "default"


def test_ini_key_in_other_section_not_touched():
    out = gamecfg.write_value(INI, "POST_PROCESS", "VSYNC", "0")
    assert gamecfg.read_value(out, "VIDEO", "VSYNC") == "1"
    assert gamecfg.read_value(out, "POST_PROCESS", "VSYNC") == "0"


def test_ini_new_section_appended():
    out = gamecfg.write_value(INI, "CAMERA", "MODE", "OCULUS")
    assert gamecfg.read_value(out, "CAMERA", "MODE") == "OCULUS"


def test_ini_key_prefix_not_confused():
    text = "[MODE]\nFOV_X=1\nFOV=56\n"
    assert gamecfg.read_value(text, "MODE", "FOV") == "56"
    assert "FOV_X=1" in gamecfg.write_value(text, "MODE", "FOV", "60")


def test_schema_ids_unique_and_values_valid():
    ids = [s[1] for s in gamecfg.SCHEMA]
    assert len(ids) == len(set(ids))
    for s in gamecfg.SCHEMA:
        if s[5] == "range":
            lo, hi, step, _ = s[7]
            assert lo < hi and step > 0
    assert gamecfg._fmt("pct", None, 1.7) == "1"
    with pytest.raises(ValueError):
        gamecfg._fmt("select", [("1", "a")], "9")


def test_write_game_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(gamecfg.ac, "cfg_dir", lambda: tmp_path)
    (tmp_path / "video.ini").write_text(INI, encoding="utf-8")
    gamecfg.write({"vsync": 0, "fps": "8.33"})
    t = (tmp_path / "video.ini").read_text(encoding="utf-8")
    assert gamecfg.read_value(t, "VIDEO", "VSYNC") == "0" and gamecfg.read_value(t, "VIDEO", "FPS_CAP_MS") == "8.33"


# -- routing ---------------------------------------------------------------------------------
def _graph(tags_by_way):
    """Square of 4 nodes 1000 m apart; ways given as {way_id: (a, b, tags)}."""
    xy = {1: (0, 0), 2: (1000, 0), 3: (1000, 1000), 4: (0, 1000)}
    data = {"elements": [{"type": "way", "id": w, "nodes": [a, b], "tags": t} for w, (a, b, t) in tags_by_way.items()]}
    adj = {}
    for el in data["elements"]:
        a, b = el["nodes"]
        t = el["tags"]
        v = routing._speed(t) / 3.6
        d = np.hypot(*np.subtract(xy[a], xy[b]))
        adj.setdefault(a, []).append((b, d / v, el["id"]))
        if t.get("oneway") != "yes":
            adj.setdefault(b, []).append((a, d / v, el["id"]))
    return xy, adj


def test_astar_prefers_fast_road():
    xy, adj = _graph({10: (1, 2, {"highway": "residential"}), 11: (2, 3, {"highway": "residential"}),
                      12: (1, 4, {"highway": "primary"}), 13: (4, 3, {"highway": "primary"})})
    path, ways, t = routing._astar(xy, adj, 1, 3)
    assert ways == {12, 13} and t == pytest.approx(2000 / (80 / 3.6))


def test_astar_respects_oneway():
    xy, adj = _graph({10: (2, 1, {"highway": "primary", "oneway": "yes"}), 11: (2, 3, {"highway": "residential"}),
                      12: (1, 4, {"highway": "residential"}), 13: (4, 3, {"highway": "residential"})})
    path, ways, _ = routing._astar(xy, adj, 1, 2)
    assert 10 not in ways


def test_maxspeed_parsing():
    assert routing._speed({"highway": "primary", "maxspeed": "50"}) == 50
    assert routing._speed({"highway": "primary"}) == 80
    assert routing._speed({"highway": "primary", "maxspeed": "CH:urban"}) == 80    # zone tag not understood


def test_snap_too_far():
    with pytest.raises(routing.RouteError):
        routing._nearest({1: (0, 0)}, {1: []}, 5000, 0, "A")


def test_routing_query_excludes_driving_bans(monkeypatch):
    seen = {}

    def fake(q, log):
        seen["q"] = q
        return {"elements": []}
    monkeypatch.setattr(routing, "overpass", fake)
    routing._graph((47.0, 9.0, 47.1, 9.1), print)
    for key in ("motor_vehicle", "vehicle", "motorcar", "agricultural", "restriction"):
        assert key in seen["q"]


def test_turn_restriction_no_left():
    """Square 1-2-3-4: from way 10 (1->2) a 'no_left_turn' onto way 11 at node 2 forces the detour."""
    xy, adj = _graph({10: (1, 2, {"highway": "primary"}), 11: (2, 3, {"highway": "primary"}),
                      12: (1, 4, {"highway": "residential"}), 13: (4, 3, {"highway": "residential"})})
    rel = [{"tags": {"type": "restriction", "restriction": "no_left_turn"},
            "members": [{"type": "way", "ref": 10, "role": "from"}, {"type": "node", "ref": 2, "role": "via"},
                        {"type": "way", "ref": 11, "role": "to"}]}]
    r = routing.restrictions(rel)
    path, ways, _ = routing._astar(xy, adj, 1, 3, restr=r)
    assert ways == {12, 13}
    path, ways, _ = routing._astar(xy, adj, 1, 3)
    assert ways == {10, 11}


def test_only_restriction():
    r = routing.restrictions([{"tags": {"restriction": "only_straight_on"},
                               "members": [{"type": "way", "ref": 1, "role": "from"},
                                           {"type": "node", "ref": 5, "role": "via"},
                                           {"type": "way", "ref": 2, "role": "to"}]}])
    assert routing._allowed(r, 1, 5, 2) and not routing._allowed(r, 1, 5, 3) and routing._allowed(r, 7, 5, 3)


# -- OSM parsing ------------------------------------------------------------------------------
def test_osm_parse_ways_areas_nodes():
    from irlmap.geo import Frame
    f = Frame.around(47.04, 9.07)
    g = lambda *ll: [{"lat": a, "lon": b} for a, b in ll]
    data = {"elements": [
        {"type": "way", "id": 1, "tags": {"highway": "secondary"}, "geometry": g((47.04, 9.07), (47.041, 9.071))},
        {"type": "way", "id": 2, "tags": {"building": "yes"},
         "geometry": g((47.04, 9.07), (47.04, 9.0702), (47.0402, 9.0702), (47.04, 9.07))},
        {"type": "way", "id": 3, "tags": {"highway": "service", "area": "yes"},
         "geometry": g((47.04, 9.07), (47.04, 9.0702), (47.0402, 9.0702), (47.04, 9.07))},
        {"type": "node", "id": 9, "lat": 47.04, "lon": 9.07, "tags": {"highway": "traffic_signals"}},
        {"type": "node", "id": 8, "lat": 47.04, "lon": 9.07, "tags": {"natural": "tree"}},
        {"type": "node", "id": 7, "lat": 47.04, "lon": 9.07, "tags": {"place": "village", "name": "Netstal"}},
    ]}
    o = osm.parse(data, f)
    assert [w.id for w in o.ways] == [1, 3]            # area=yes highway stays a way (roads.build drops it)
    assert [a.id for a in o.areas] == [2] and len(o.areas[0].outers[0]) == 3
    assert len(o.trees) == 1 and o.places[0][0] == "Netstal" and o.nodes[0][0] == 9
    length = np.linalg.norm(o.ways[0].pts[1] - o.ways[0].pts[0])
    assert 125 < length < 145                          # 0.001 deg ~ 111 m north, 76 m east


def test_join_rings():
    r = osm._join_rings([[(0, 0), (1, 0)], [(1, 1), (1, 0)], [(1, 1), (0, 1), (0, 0)]])
    assert len(r) == 1 and r[0][0] == r[0][-1]


# -- mesh helpers -------------------------------------------------------------------------------
def test_triangulate_concave_area():
    ring = np.array([[0, 0], [10, 0], [10, 10], [5, 4], [0, 10.0]])
    tris = mesh.triangulate(mesh.clean_ring(ring))
    cr = lambda u, v: u[0] * v[1] - u[1] * v[0]
    area = sum(abs(cr(ring[b] - ring[a], ring[c] - ring[a])) / 2 for a, b, c in tris)
    assert len(tris) == 3 and area == pytest.approx(abs(mesh.signed_area(ring)))


def test_clean_ring_ccw():
    cw = np.array([[0, 0], [0, 1], [1, 1], [1, 0.0]])
    assert mesh.signed_area(mesh.clean_ring(cw)) > 0


# -- version -----------------------------------------------------------------------------------
def test_changelog_matches_version():
    assert version.CHANGELOG[0]["version"] == version.VERSION
    assert version.CHANGELOG[0]["generator"] == version.GENERATOR
    gens = [c["generator"] for c in version.CHANGELOG]
    assert gens == sorted(gens, reverse=True)


# -- Rust kernels ---------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def rust_lib(tmp_path_factory):
    cargo = shutil.which("cargo")
    crate = Path(__file__).resolve().parent.parent / "native"
    if not cargo or not (crate / "Cargo.toml").exists():
        pytest.skip("no cargo")
    target = tmp_path_factory.mktemp("cargo")
    r = subprocess.run([cargo, "build", "--release", "--offline", "-q"], cwd=crate,
                       env={**os.environ, "CARGO_TARGET_DIR": str(target)}, capture_output=True, text=True)
    if r.returncode:
        r = subprocess.run([cargo, "build", "--release", "-q"], cwd=crate,
                           env={**os.environ, "CARGO_TARGET_DIR": str(target)}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rel = target / "release"
    so = next(p for p in rel.iterdir() if p.suffix in (".so", ".dll", ".dylib") and "irlmap_native" in p.name)
    return so


def test_rust_matches_numpy(rust_lib, monkeypatch):
    """The Rust kernels give the same bytes / numbers as the numpy code (built fresh from native/;
    the installed irlmap_native.dll is never touched)."""
    from irlmap import dds, native
    from irlmap.scene import roads as R
    rng = np.random.default_rng(5)
    img = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    p, a, b = rng.random((200, 2)) * 50, rng.random((30, 2)) * 50, rng.random((30, 2)) * 50
    monkeypatch.setattr(native, "lib", None)
    ref_bc1 = dds.bc1_blocks(img)
    ref = R._project_many(p, a, b)

    class _P:                      # native._load looks next to its own file: point it at the fresh build
        def __init__(self, *_):
            pass

        def with_name(self, _):
            return rust_lib
    monkeypatch.delenv("IRLMAP_NO_NATIVE", raising=False)
    monkeypatch.setattr(native, "Path", _P)
    lib = native._load()
    assert lib is not None, "ABI mismatch between native/ and native.py"
    monkeypatch.setattr(native, "lib", lib)
    assert native.bc1(img) == ref_bc1
    t, d, o = native.project_many(p, a, b)
    assert np.allclose(t, ref[0]) and np.allclose(d, ref[1]) and np.allclose(o, ref[2])


def test_farland_grid_fits_blocks_and_haze():
    """Distant land: whole grid cells per block (no overlap between blocks), the photo level is known,
    and the haze keeps the image size and pulls colours towards grey-blue."""
    from PIL import Image
    from irlmap.scene import farland as F
    for step, block, level in ((F.NEAR_STEP, F.NEAR_BLOCK, F.NEAR_LEVEL), (F.FAR_STEP, F.FAR_BLOCK, F.FAR_LEVEL)):
        assert (block / step).is_integer() and (block / step + 1) ** 2 < 65000
        assert level in F.WMTS_RES and block / F.WMTS_RES[level] >= F.TEX_PX * 0.6
    img = Image.new("RGB", (8, 8), (40, 140, 30))
    out = np.asarray(F.haze(img)).astype(int)[0, 0]
    assert out.shape == (3,) and out[1] < 140 and out[2] > 30 and F.haze(img).size == (8, 8)


def test_farland_forest_canopy_mask():
    """Dark green photo areas count as forest (the distant ground is lifted there for a canopy
    silhouette); meadow, a dark roof and water do not."""
    from PIL import Image
    from irlmap.scene import farland as F
    a = np.zeros((256, 256, 3), np.uint8)
    a[:, :128] = (40, 62, 30)        # forest (west half)
    a[:, 128:] = (110, 140, 70)      # meadow
    a[200:, 200:] = (45, 45, 48)     # dark roof / asphalt
    a[:40, 200:] = (30, 45, 60)      # lake
    img = Image.fromarray(a)
    xs = np.array([200.0, 800.0, 900.0, 900.0])
    ys = np.array([500.0, 500.0, 100.0, 950.0])     # (row 0 = north = y 1024)
    m = F.forest_mask(img, 0.0, 0.0, 1024.0, xs, ys)
    assert m[0] > 0.9 and m[1] < 0.1 and m[2] < 0.1 and m[3] < 0.1
    d = F._border_distance(np.array([0.0, 30.0]), np.array([0.0, 40.0]), np.array([0.0]), np.array([0.0]))
    assert np.allclose(d, [0, 50])


def test_trees_from_surface_model():
    """Crown tops in DSM - DTM become trees with their measured height; a flat roof, a building
    footprint, a mapped forest and a spot next to an OSM tree do not."""
    from irlmap.scene import trees as T
    from irlmap.sources.osm import Area

    class Reg:
        tiles = {(0, 0)}

    rng = np.random.default_rng(1)
    bumps = [((30.0, 30.0), 12.0), ((90.0, 30.0), 9.0), ((30.0, 100.0), 14.0), ((100.0, 100.0), 10.0)]

    class Dem:
        def sample(self, x, y):
            return np.zeros(np.shape(x))

    class Dsm:
        def sample(self, x, y):
            x, y = np.asarray(x), np.asarray(y)
            z = np.zeros(x.shape)
            for (cx, cy), h in bumps:          # round crowns with leafy noise
                r = np.hypot(x - cx, y - cy)
                z = np.maximum(z, np.where(r < 4, h * np.sqrt(np.clip(1 - (r / 4) ** 2, 0, 1)), 0))
            z += (z > 0) * rng.uniform(-0.6, 0.6, x.shape)
            z = np.where((abs(x - 64) < 8) & (abs(y - 64) < 8), 7.0, z)    # flat roof without footprint
            return z

    forest = Area(1, {"landuse": "forest"}, [np.array([[20, 90], [40, 90], [40, 110], [20, 110], [20, 90.0]])])
    house = np.array([[85, 25], [95, 25], [95, 35], [85, 35], [85, 25.0]])
    xy, h = T.from_surface(Dem(), Dsm(), Reg(), [forest], [house], known=np.array([[101.0, 101.0]]),
                           log=lambda m: None)
    assert len(xy) == 1 and np.allclose(xy[0], (30, 30), atol=2.5) and 10 < h[0] < 13


def test_overpass_skips_html_200_and_retries(monkeypatch, tmp_path):
    """A mirror with a broken database answers HTTP 200 with an HTML page: not cached, not used; when
    every mirror fails, all are asked again after a pause."""
    from irlmap import net
    from irlmap.sources import osm as O

    class Resp:
        def __init__(self, code, body):
            self.status_code, self.content = code, body

        def raise_for_status(self):
            if self.status_code >= 400:
                raise net.requests.HTTPError(f"HTTP {self.status_code}", response=self)

    calls = []

    def post(url, data=None, timeout=None):
        calls.append(url)
        if len(calls) <= 2 * len(O.OVERPASS_MIRRORS):          # first round: everything broken
            return Resp(200, b"<html>runtime error: open64 osm3s_osm_base</html>")
        return Resp(200, b'{"elements": [{"type": "node", "id": 1}]}')

    monkeypatch.setattr(net._session, "post", post)
    monkeypatch.setattr(net, "cache_path", lambda key, suffix: tmp_path / (str(abs(hash(key))) + suffix))
    monkeypatch.setattr(net.time, "sleep", lambda s: None)
    monkeypatch.setattr(O.time, "sleep", lambda s: None)
    monkeypatch.setattr(O, "HEDGE_S", 0.01)
    data = O.overpass("[out:json];node(1);out;", log=lambda m: None)
    assert data["elements"][0]["id"] == 1
    for f in tmp_path.iterdir():
        assert f.read_bytes().startswith(b"{")                   # no HTML page in the cache


def test_building_mask_catches_trees_in_houses():
    from irlmap.mesh import Mesh
    from irlmap.scene import trees as T
    house = Mesh()
    house.add_quad("irl_roof_tile_0", [(0, 0, 8), (10, 0, 8), (10, 8, 8), (0, 8, 8)], (0, 0, 1),
                   [(0, 0), (1, 0), (1, 1), (0, 1)])
    m = T.BuildingMask([(house, (100.0, 200.0))], margin=1.5)
    pts = np.array([[105.0, 204.0], [111.0, 204.0], [114.0, 204.0], [50.0, 50.0]])
    assert list(m.inside(pts)) == [True, True, False, False]


def test_road_json_follows_route_heights():
    import types
    import numpy as np
    from irlmap.export import assetto
    from irlmap.geo import Frame, Region
    r = types.SimpleNamespace(pts=np.column_stack([np.linspace(0, 400, 81), np.zeros(81)]), z=np.linspace(500, 520, 81))
    scene = types.SimpleNamespace(route=np.array([[0.0, 0.0], [400.0, 0.0]]), roads=[r],
                                  region=Region(Frame(2700000, 1200000)))
    road = assetto._road_json(scene)
    pts = np.array(road["pts"])
    assert road["frame"] == [2700000, 1200000] and len(pts) == 101
    assert abs(pts[0, 1] - 500) < 0.3 and abs(pts[-1, 1] - 520) < 0.3 and abs(pts[-1, 2]) < 1e-6
