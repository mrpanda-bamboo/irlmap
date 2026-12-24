"""In-game files: kn5 writer/reader, AC axes, spawn dummies, surfaces.ini, DDS, road textures, AI line."""
import configparser
import struct

import numpy as np
import pytest
from PIL import Image

from irlmap import dds, textures
from irlmap.export import ailine, assetto, kn5
from irlmap.scene import roads as R
from irlmap.scene import signage as signage_mod
from pathlib import Path


# -- kn5 ------------------------------------------------------------------------------
def _sample_kn5(path):
    w = kn5.Writer()
    w.texture("t.dds", dds.encode_dxt1(Image.new("RGB", (16, 16), (120, 130, 140))))
    m = w.material(kn5.Material("road_2way_w14", "ksPerPixelMultiMap_NMDetail",
                                {"ksDiffuse": 0.32, "ksEmissive": (0, 0, 0)}, {"txDiffuse": "t.dds"}))
    pos = np.array([[0, 0, 0], [10, 0, 0], [0, 0, -10], [10, 0, -10]], float)
    nrm = np.tile([0, 1.0, 0], (4, 1))
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1.0]])
    w.root.children.append(kn5.mesh_node("1ROAD_test", pos, nrm, uv, [[0, 2, 1], [1, 2, 3]], m))
    w.root.children.append(assetto._dummy("AC_START_0", (5.0, 5.0, 100.0), (0.0, 1.0)))
    w.write(path)


def test_kn5_round_trip(tmp_path):
    p = tmp_path / "t.kn5"
    _sample_kn5(p)
    version, tex, mats, root = kn5.read(p)
    assert version == 5 and "t.dds" in tex and mats[0].name == "road_2way_w14"
    names = [n.name for n, _ in kn5.walk(root)]
    assert "1ROAD_test" in names and "AC_START_0" in names
    mesh = next(n for n, _ in kn5.walk(root) if n.name == "1ROAD_test")
    assert len(mesh.verts) == 4 and len(mesh.indices) == 6


class _Region:
    def contains(self, x, y):
        return np.ones(np.shape(x), bool)


class _Dem:
    """5 % slope towards the east."""
    def sample(self, x, y):
        return 500 + 0.05 * np.asarray(x, float)


def _built_road(tmp_path):
    from irlmap.sources.osm import Way
    rs = R.build([Way(1, {"highway": "secondary"}, np.array([[0, 0], [100, 0], [150, 40.0]]))], _Region())
    idx = R.profiles(rs, _Dem(), log=lambda m: None)
    w = kn5.Writer()
    for name, r, mesh in R.ribbons(rs, index=idx):
        ids = {k: w.material(kn5.Material(k, "ksPerPixel")) for k in mesh.parts}
        w.root.children += assetto._mesh_nodes(w, mesh, "1ROAD_" + name, ids)
    p = tmp_path / "road.kn5"
    w.write(p)
    return rs, kn5.read(p)[3]


def test_road_mesh_pipeline_winding_and_normals(tmp_path):
    """OSM way -> profile -> ribbon -> kn5: triangles wound consistently with their normals (AC culls
    back faces) and normals pointing up."""
    _, root = _built_road(tmp_path)
    meshes = [n for n, _ in kn5.walk(root) if n.cls == 2]
    assert meshes
    for m in meshes:
        pos = m.verts["pos"].astype(float)
        t = m.indices.reshape(-1, 3).astype(int)
        fn = np.cross(pos[t[:, 1]] - pos[t[:, 0]], pos[t[:, 2]] - pos[t[:, 0]])
        vn = m.verts["nrm"][t[:, 0]]
        assert ((fn * vn).sum(1) > 0).all()
        assert (m.verts["nrm"][:, 1] > 0.9).mean() > 0.6


def test_road_mesh_width_and_height(tmp_path):
    """The carriageway in the kn5 is as wide as the road (7 m secondary) and follows the DEM slope."""
    rs, root = _built_road(tmp_path)
    pos = np.concatenate([n.verts["pos"].astype(float) for n, _ in kn5.walk(root) if n.cls == 2])
    sec = pos[np.abs(pos[:, 0] - 50) < 0.6]           # cross-section at x = 50 m (S-bend: banked)
    width = sec[:, 2].max() - sec[:, 2].min()          # (skirts included)
    assert 6.8 <= width <= 7.0 + 2 * R.SKIRT + 0.3, width
    centre = sec[np.argsort(np.abs(sec[:, 2] - np.median(sec[:, 2])))[:3]]
    assert abs(centre[:, 1].mean() - (500 + 0.05 * 50)) < 0.15


def test_kn5_rejects_large_mesh():
    with pytest.raises(AssertionError):
        kn5.mesh_node("x", np.zeros((70000, 3)), np.zeros((70000, 3)), np.zeros((70000, 2)), [[0, 1, 2]], 0)


def test_tangents_unit_and_orthogonal():
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 0, -1.0]], np.float32)
    nrm = np.tile([0, 1.0, 0], (3, 1)).astype(np.float32)
    t = kn5._tangents(pos, nrm, np.array([[0, 0], [1, 0], [0, 1.0]], np.float32), np.array([[0, 2, 1]]))
    assert np.allclose(np.linalg.norm(t, axis=1), 1, atol=1e-5)
    assert np.allclose((t * nrm).sum(1), 0, atol=1e-5)


# -- axes / spawn -------------------------------------------------------------------------
def test_to_ac_axes():
    assert np.allclose(assetto.to_ac(np.array([[1.0, 2.0, 3.0]])), [[1, 3, -2]])


def test_spawn_dummy_faces_heading():
    """Heading north (+y local) must be -Z in AC; the matrix rows must be orthonormal."""
    d = assetto._dummy("AC_START_0", (0, 0, 0), (0.0, 1.0))
    m = d.matrix.astype(float)
    assert np.allclose(m[2, :3], [0, 0, -1]) and np.allclose(m[1, :3], [0, 1, 0])
    assert np.allclose(m[:3, :3] @ m[:3, :3].T, np.eye(3), atol=1e-6)
    assert np.linalg.det(m[:3, :3]) > 0


# -- data files ---------------------------------------------------------------------------
def test_surfaces_ini():
    cp = configparser.ConfigParser()
    cp.optionxform = str
    cp.read_string(assetto.SURFACES)
    keys = {cp[s]["KEY"]: cp[s] for s in cp.sections()}
    assert set(keys) >= {"ROAD", "GROUND", "GRAVEL"}
    assert 0.9 <= float(keys["ROAD"]["FRICTION"]) <= 1.0
    assert float(keys["GROUND"]["FRICTION"]) < float(keys["GRAVEL"]["FRICTION"]) < float(keys["ROAD"]["FRICTION"])
    for s in keys.values():
        assert s["IS_VALID_TRACK"] in ("0", "1")


def test_surfaces_cover_mesh_prefixes():
    """Every physics prefix used by the generator (1ROAD_, 1GROUND_, 1GRAVEL_) has a surface; 1WALL_
    is built into AC."""
    used = {"ROAD", "GROUND", "GRAVEL"}
    assert used <= {line.split("=")[1] for line in assetto.SURFACES.splitlines() if line.startswith("KEY=")}


def test_ext_config_parses():
    cp = configparser.ConfigParser(strict=False)
    cp.read_string(assetto.EXT_CONFIG)
    assert cp.has_section("GRASS_FX")


def test_ext_config_night_and_rain():
    """CSP: lamps light the road at night (one light per lamp head), tunnel lamps always; RainFX
    covers every road material and marks the paint slippery. Every material named exists."""
    cp = configparser.ConfigParser(strict=False, inline_comment_prefixes=(";",))
    cp.optionxform = str
    cp.read_string(assetto.EXT_CONFIG)
    assert cp.has_section("INCLUDE: common/conditions.ini")
    lamps, tunnel = cp["LIGHT_SERIES_0"], cp["LIGHT_SERIES_1"]
    assert lamps["MATERIALS"] == "rs_lamp" and lamps["CONDITION"] == "NIGHT_SMOOTH"
    assert float(lamps["CLUSTER_THRESHOLD"]) < signage_mod.LAMP_EVERY / 2
    assert tunnel["MATERIALS"] == "irl_tunnel_lamp" and "CONDITION" not in tunnel
    assert cp["MATERIAL_ADJUSTMENT_0"]["KEY_0"] == "ksEmissive"
    rain = cp["RAIN_FX"]
    assert "road_?" in rain["PUDDLES_MATERIALS"] and "road_?" in rain["SOAKING_MATERIALS"]
    assert "rs_paint" in rain["LINES_MATERIALS"] and "t_?" in rain["ROUGH_MATERIALS"]
    src = Path(assetto.__file__).read_text(encoding="utf-8")
    for key in ("PUDDLES_MATERIALS", "SOAKING_MATERIALS", "LINES_MATERIALS", "ROUGH_MATERIALS", "SMOOTH_MATERIALS"):
        for m in (x.strip() for x in rain[key].split(",")):
            stem = m.rstrip("?").rstrip("_")
            assert stem in src or stem in ("far", "near", "t", "tl", "irl_wall", "irl_roof", "tree"), m


# -- DDS ------------------------------------------------------------------------------------
def test_dxt1_header_and_size():
    img = Image.new("RGB", (256, 128), (10, 200, 30))
    b = dds.encode_dxt1(img)
    assert b[:4] == b"DDS "
    h, w = struct.unpack_from("<2I", b, 12)
    assert (w, h) == (256, 128)
    mips = struct.unpack_from("<I", b, 28)[0]
    assert mips >= 6
    assert b[84:88] == b"DXT1"


def test_dxt1_colour_fidelity():
    rng = np.random.default_rng(3)
    a = (rng.random((64, 64, 3)) * 60 + np.linspace(0, 180, 64)[None, :, None]).astype(np.uint8)
    out = dds.decode_dxt1_top(dds.encode_dxt1(Image.fromarray(a)))
    assert np.abs(out.astype(int) - a.astype(int)).mean() < 12


# -- road texture: real-world marking sizes -------------------------------------------------
def _paint(width, style="2way"):
    _, _, _, paint = textures.road_textures(width, style, lanes=2, w=512, h=2048)
    return paint


def test_marking_line_width_15cm():
    w = 7.0
    paint = _paint(w)
    col = paint.max(axis=0) > 0
    # edge line: count texels of the first painted run
    runs = np.diff(np.r_[0, col.astype(int), 0])
    starts, ends = np.flatnonzero(runs == 1), np.flatnonzero(runs == -1)
    widths_m = (ends - starts) / paint.shape[1] * w
    assert len(widths_m) == 3                      # edge, centre, edge
    assert np.all(np.abs(widths_m - 0.15) < 0.04), widths_m


@pytest.mark.parametrize("centre,dash,period", [("d3", 3.0, 9.0), ("d6", 6.0, 18.0), ("vw", 4.0, 6.0),
                                                  ("sl", 36.0, 36.0)])
def test_centre_line_swiss_patterns(centre, dash, period):
    """SSV: Leitlinie 3/6 in towns, 6/12 outside, Vorwarnlinie 4/2, Sicherheitslinie solid."""
    _, _, _, paint = textures.road_textures(7.0, "2way", centre=centre, w=512, h=2048)
    col = paint[:, paint.shape[1] // 2] > 0
    assert col.mean() * textures.LINE_TILE_M == pytest.approx(dash / period * 36, abs=0.15)


def test_urban_has_no_edge_lines_and_cycle_lane_is_yellow():
    d, _, _, paint = textures.road_textures(8.0, "2way", centre="d3", edges=False, cycle="right", w=512, h=2048)
    a = np.asarray(d.convert("RGB")).astype(float)
    edge_col = int(0.30 / 8 * 512)
    assert paint[:, edge_col].max() == 0
    cyc_col = int((1 - textures.CYCLE_W / 8) * 512)
    px = a[:, cyc_col - 1:cyc_col + 2].reshape(-1, 3)
    yellowish = px[(px[:, 0] - px[:, 2]) > 60]
    assert len(yellowish) > 100


def test_one_lane_road_unmarked():
    assert _paint(4.0, "plain").max() == 0


# -- AI line --------------------------------------------------------------------------------
def _road(pts, z=500.0, **kw):
    pts = np.asarray(pts, float)
    r = R.Road(1, kw.get("kind", "secondary"), pts, kw.get("width", 7.0), 2, False, False, "asphalt",
               kw.get("prio", 7), True, on_route=True, maxspeed=kw.get("maxspeed", ""))
    r.z = np.full(len(pts), z) if np.isscalar(z) else np.asarray(z, float)
    return r


def _parse_ai(b):
    ver, n, _, _ = struct.unpack_from("<4i", b, 0)
    o = 16
    pts = np.frombuffer(b, dtype=[("p", "<f4", 3), ("s", "<f4"), ("i", "<i4")], count=n, offset=o)
    o += n * 20
    m = struct.unpack_from("<i", b, o)[0]
    o += 4
    extra = np.frombuffer(b, dtype="<f4", count=m * 18, offset=o).reshape(m, 18)
    o += m * 72
    grid = struct.unpack_from("<i", b, o)[0]
    return ver, pts, extra, grid, o + 4


def test_ai_file_format():
    xs = np.arange(0, 500.0, 1.0)
    road = _road(np.column_stack([xs, np.zeros_like(xs)]))
    b = ailine.build([road], np.column_stack([xs, np.zeros_like(xs)]))
    ver, pts, extra, grid, end = _parse_ai(b)
    assert ver == 7 and end == len(b) and grid == 0
    assert len(pts) == len(extra)
    assert np.all(np.diff(pts["s"]) > 0)
    # straight road: the racing line stays on the crown, LIFT above the surface (never in it)
    assert np.allclose(pts["p"][:, 1], 500.0 + ailine.LIFT, atol=2e-3)
    assert np.allclose(pts["p"][20:-20, 2], 0.0, atol=1e-2)


def test_ai_speed_respects_corners():
    arc = np.radians(np.linspace(0, 180, 400))
    straight = np.column_stack([np.linspace(-300, 0, 300), np.zeros(300)])
    bend = np.column_stack([30 * np.sin(arc), 30 * (1 - np.cos(arc))])
    route = np.vstack([straight, bend[1:]])
    b = ailine.build([_road(route)], route)
    _, pts, extra, _, _ = _parse_ai(b)
    v = extra[:, 0]
    in_bend = (pts["s"] > 330) & (pts["s"] < pts["s"][-1] - 20)
    assert v[in_bend].max() <= np.sqrt(ailine.LAT_G * 42) * 1.05      # (racing line over both lanes: r ~ 30 + 2 x 2.4 + exit)


def test_ai_uses_maxspeed_tag():
    """A straight main road tagged maxspeed=50 inside a village: real traffic drives 50 km/h,
    the traffic lanes keep to it (the ideal line is the player's, without a limit)."""
    xs = np.arange(0, 1500.0, 1.0)
    pts = np.column_stack([xs, np.zeros_like(xs)])
    lanes = ailine.traffic_lanes([_road(pts, maxspeed="50", prio=8)], pts)
    assert lanes and max(max(l["v"]) for _, _, l in lanes) <= 50.5


def test_ai_racing_line_uses_width():
    """Round 17: the ideal line is a racing line over the whole carriageway (both lanes), kept
    EDGE_MARGIN inside the edges: in a bend it cuts towards the inside, never beyond the edge."""
    arc = np.radians(np.linspace(0, 90, 160))
    a = np.column_stack([np.linspace(-200, 0, 200), np.zeros(200)])
    bend = np.column_stack([60 * np.sin(arc), 60 * (1 - np.cos(arc))])
    c = np.column_stack([np.full(200, 60.0), np.linspace(60, 260, 200)])
    route = np.vstack([a, bend[1:], c[1:]])
    _, p, extra, _, _ = _parse_ai(ailine.build([_road(route, width=7.0)], route))
    side_l, side_r = extra[:, 5], extra[:, 6]
    assert min(side_l.min(), side_r.min()) >= ailine.EDGE_MARGIN - 0.05
    assert np.abs(side_l - side_r).max() > 2.0, "racing line stays on the centre"


def test_racing_offset_bounds_and_islands():
    xs = np.arange(0, 300.0, 1.0)
    xy = np.column_stack([xs, 5 * np.sin(xs / 25)])
    left = right = np.full(len(xs), 3.5)
    o = ailine.racing_offset(xy, left, right)
    assert o.min() >= -(3.5 - ailine.EDGE_MARGIN) - 1e-9 and o.max() <= 3.5 - ailine.EDGE_MARGIN + 1e-9
    lo = np.full(len(xs), -np.inf)
    lo[100:150] = 1.5                       # an island: stay right of it
    o2 = ailine.racing_offset(xy, left, right, lo_min=lo)
    assert o2[100:150].min() >= 1.5 - 1e-9


def test_ideal_line_colours():
    """Green on the straight, orange before the braking point, red before the bend, never green inside it."""
    a = np.linspace(0, np.pi / 2, 48)
    pts = np.vstack([np.column_stack([np.arange(0, 600.0), np.zeros(600)]),
                     np.column_stack([600 + 30 * np.sin(a), 30 - 30 * np.cos(a)]),
                     np.column_stack([np.full(400, 630.0), np.arange(31, 431.0)])])
    _, p, extra, _, _ = _parse_ai(ailine.build([_road(pts, prio=8)], pts))
    s, gas, brake = p["s"], extra[:, 1], extra[:, 2]
    assert gas[(s > 50) & (s < 380)].min() > 0.95 and brake[s < 400].max() == 0
    red = s[brake > 0.1].min()
    ahead = (s > red - 40) & (s < red - 2)
    assert (gas[ahead] > 0.1).all() and (gas[ahead] < 0.9).all() and brake[ahead].max() == 0
    assert brake[(s > 500) & (s < 600)].max() > 0.5
    assert gas[(s > 603) & (s < 617)].max() < 0.7
    assert gas[(s > 720) & (s < 900)].min() > 0.95


def test_ideal_line_slight_bend_is_orange():
    """A bend taken without braking (radius 150 m) is orange, with some metres of warning before it."""
    a = np.linspace(0, np.radians(40), 100)
    pts = np.vstack([np.column_stack([np.arange(0, 400.0), np.zeros(400)]),
                     np.column_stack([400 + 150 * np.sin(a), 150 - 150 * np.cos(a)])])
    end = np.array([np.cos(a[-1]), np.sin(a[-1])])
    pts = np.vstack([pts, pts[-1] + np.arange(1, 300.0)[:, None] * end])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    bend = (s > 406) & (s < 500)
    v, gas, brake = ailine.pace(s, np.where((s > 400) & (s < 505), 150.0, 9999.0))
    assert (gas[bend] < 0.9).all() and brake[bend].max() == 0
    assert gas[(s > 375) & (s < 398)].max() < 0.9 and gas[(s > 20) & (s < 300)].min() > 0.9


def test_hide_crew(tmp_path, monkeypatch):
    from irlmap import ac
    monkeypatch.setattr(ac, "cfg_dir", lambda: tmp_path)
    f = tmp_path / "extension" / "track_adjustments.ini"
    ac.hide_crew()
    assert "[CREW]\nHIDE_IN_SINGLE_PRACTICE_SESSION=1" in f.read_text()
    f.write_text("[SPECTATORS]\nHIDE_ALL=1\n\n[CREW]\nHIDE_FOR_AI=0\n")
    ac.hide_crew()
    ac.hide_crew()
    t = f.read_text()
    assert t.count("HIDE_IN_SINGLE_PRACTICE_SESSION=1") == 1 and "HIDE_ALL=1" in t and "HIDE_FOR_AI=0" in t


def test_ai_swiss_default_limits():
    """Without a maxspeed tag: 80 km/h outside built-up areas, 50 inside (Road.urban)."""
    xs = np.arange(0, 1500.0, 1.0)
    pts = np.column_stack([xs, np.zeros_like(xs)])
    r = _road(pts, prio=8)
    r.urban = xs > 750
    lane = next(l for n, _, l in ailine.traffic_lanes([r], pts) if n == "fwd")
    v, s = np.array(lane["v"]), np.arange(len(lane["v"])) * lane["step"]
    assert v[s < 650].max() == pytest.approx(80, abs=1)
    assert v[s > 760].max() <= 50.5                 # braked down before the village


def test_speed_limit_parsing():
    assert R.parse_speed("CH:urban") == 50 and R.parse_speed("60") == 60 and R.parse_speed("none") is None
    r = _road(np.array([[0, 0], [10, 0.0]]), kind="motorway")
    assert R.speed_limit(r).max() == 120


def test_start_slots_behind_spawn():
    from irlmap import pipeline
    xs = np.arange(0, 400.0, 1.0)
    r = _road(np.column_stack([xs, np.zeros_like(xs)]))
    sp = pipeline.Spawn(250.0, -1.75, 500.0, 1.0, 0.0)
    slots = pipeline._slots([r], sp)
    assert len(slots) == pipeline.SLOTS
    xs_ = [q.x for q in slots]
    assert all(x < 250 for x in xs_) and np.allclose(np.diff(xs_), -pipeline.SLOT_GAP, atol=0.5)
    assert all(abs(q.y + 1.75) < 0.05 and q.dx > 0.99 for q in slots)      # right lane, same direction
    sp = pipeline.Spawn(20.0, -1.75, 500.0, 1.0, 0.0)                         # road ends behind: go ahead
    slots = pipeline._slots([r], sp)
    assert len(slots) == pipeline.SLOTS and len({round(q.x) for q in slots}) == pipeline.SLOTS


def test_deshadow_lifts_cast_shadow_not_forest():
    """A house shadow on a meadow is lifted towards the meadow; an all-dark forest stays dark."""
    meadow = np.full((256, 256, 3), (0.42, 0.52, 0.26), np.float32)
    meadow[100:140, 100:160] = (0.10, 0.13, 0.12)          # cast shadow, bluish
    out = assetto._deshadow(meadow.copy())
    assert out[120, 130].mean() > 0.2 and out[120, 130, 2] < out[120, 130, 1]
    assert np.allclose(out[10, 10], meadow[10, 10], atol=0.01)
    forest = np.full((256, 256, 3), (0.09, 0.12, 0.07), np.float32)
    assert np.allclose(assetto._deshadow(forest.copy()), forest, atol=0.01)


def test_normal_map_from_diffuse():
    """Joints in a texture (dark lines) become relief: the normal map tilts at them and is flat
    (128,128,255) on the plain surface."""
    a = np.full((64, 64, 3), 160, np.uint8)
    a[:, 30:34] = 40
    nm = np.asarray(assetto._normal_map(Image.fromarray(a), 3.0)).astype(int)
    assert abs(nm[5, 5, 0] - 128) <= 2 and nm[5, 5, 2] > 250
    assert abs(nm[5, 29, 0] - 128) > 20                     # the edge of the joint is tilted


def test_nm_material_uses_normal_texture():
    w = kn5.Writer()
    img = Image.new("RGB", (32, 32), (120, 120, 120))
    w.texture("x.dds", dds.encode_dxt1(img))
    mid = assetto._nm_mat(w, "x", "x.dds", img, 2.0, ksAmbient=0.3)
    m = w.materials[mid]
    assert m.shader == "ksPerPixelNM" and m.textures["txNormal"] == "x_nm.dds" and "x_nm.dds" in w.textures


def test_road_wear_features():
    """Asphalt carries repairs and sealed cracks; manhole covers only in towns (d3) and never on the
    painted lines; the texture still tiles (top and bottom rows alike)."""
    h, w = 2048, 512
    got = [textures._road_wear(h, w, 7.0, 36.0, np.random.default_rng(s), "2way", "d3") for s in range(6)]
    assert all(g[2].any() for g in got)                          # cracks on every tile
    assert sum((g[0] != 0).any() and g[1].any() for g in got) >= 4   # repairs on most
    rural = textures._road_wear(h, w, 7.0, 36.0, np.random.default_rng(3), "2way", "d6")
    assert not rural[3].any()                                   # no manholes outside towns
    found = False
    for seed in range(12):
        d, _, _, paint = textures.road_textures(7.0, "2way", seed=seed, centre="d3")
        _, _, _, metal, _ = textures._road_wear(h, w, 7.0, 36.0, np.random.default_rng(seed), "2way", "d3")
        found |= metal.any()
        assert not (metal > 0.5)[:, w // 2 - 6:w // 2 + 6].any()   # not on the centre line
    assert found
    a = np.asarray(d).astype(float)
    assert np.abs(a[0] - a[-1]).mean() < 25


def test_roadside_materials_cover_every_part(monkeypatch):
    """Every roadside material the scene can make has a kn5 material (offline: no Kunos textures)."""
    from irlmap import kunos
    monkeypatch.setattr(kunos, "image", lambda *a, **k: None)
    monkeypatch.setattr(kunos, "neutral_detail", lambda *a, **k: None)
    w = kn5.Writer()
    ids = {}
    assetto._roadside_materials(w, ids)
    for mat in ("bw_wall", "bw_hedge", "bw_fence", "bw_glass", "bw_hydrant", "rs_metal", "rs_rock", "sw_walk"):
        assert mat in ids, mat
    assert w.materials[ids["rs_metal"]].textures["txDiffuse"] == "rs_rail.dds"
