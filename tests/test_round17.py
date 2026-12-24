"""Round 17 (2.5.0): ribbon UVs on widened parts, round signs, bus stops without "H" sign, speed signs
only for mapped limits, traffic islands on the centre line, facade lines, petrol stations."""
import numpy as np
import pytest

from irlmap.mesh import Mesh
from irlmap.scene import roads as R


class Dem:
    def sample(self, x, y):
        return np.full(np.shape(x), 500.0)


def _scene(way, region_all, **tags):
    rs = R.build([way([[0, 0], [100, 0], [200, 0]], **tags)], region_all)
    idx = R.profiles(rs, Dem(), log=lambda m: None)
    return rs, idx


# -- stretched texture ------------------------------------------------------------------------------
def test_widened_strips_are_plain_asphalt_with_world_uv(way, region_all):
    rs, idx = _scene(way, region_all)
    r = rs[0]
    r.flare = np.where(np.abs(r.pts[:, 0] - 100) < 20, 1.5, 0.0)
    meshes = [m for _, _, m in R.ribbons(rs, index=idx)]
    pave = [m.parts["pave_asphalt"] for m in meshes if "pave_asphalt" in m.parts]
    assert pave and all(p.indices for p in pave)
    for p in pave:
        P, U = np.array(p.positions), np.array(p.uvs)
        assert np.allclose(U, P[:, :2] / 12.0)
        assert (np.abs(P[:, 1]) >= r.hw - 1e-6).all()


def test_marked_part_has_no_triangle_over_the_flare(way, region_all):
    rs, idx = _scene(way, region_all)
    r = rs[0]
    r.flare = np.full(len(r.pts), 1.0)
    for _, _, m in R.ribbons(rs, index=idx):
        mat = [k for k in m.parts if k != "pave_asphalt"][0]
        part = m.parts[mat]
        P = np.array(part.positions)
        tri = P[np.array(part.indices)]
        lat = np.abs(tri[:, :, 1])
        # triangles touching a point between hw and hw + flare must be skirts (they go further out)
        between = (lat > r.hw + 0.05) & (lat < r.hw + 0.95)
        assert not between.any()


# -- signs ------------------------------------------------------------------------------------------
def test_sign_shapes():
    from irlmap.scene import signage
    assert len(signage.sign_shape(80)) >= 16              # round
    assert len(signage.sign_shape("give_way")) == 3        # triangle
    assert len(signage.sign_shape("stop")) == 8            # octagon
    m = Mesh()
    signage._shaped_plate(m, "rs_sign", np.array([0.0, 0.0]), 2.0, np.array([0.0, -1.0]), 0.7,
                          signage.SIGN_CELLS[80], signage.sign_shape(80))
    P = np.array(m.parts["rs_sign"].positions)
    r = np.hypot(P[:, 0], P[:, 2] - 2.35)
    assert r.max() < 0.36                                  # nothing beyond the disc (no square corners)


def test_bus_stop_has_no_h_sign(way, region_all):
    from irlmap.scene import signage
    rs, idx = _scene(way, region_all)
    m = Mesh()
    nodes = [(1, {"highway": "bus_stop"}, np.array([100.0, -5.0]))]
    assert signage._bus_stops(m, rs, idx, nodes, ground=lambda x, y: 500.0) == 1
    assert "rs_sign" not in m.parts


def test_no_speed_sign_for_general_limits(way, region_all):
    from irlmap.scene import signage
    rs, idx = _scene(way, region_all)
    rs[0].urban = rs[0].pts[:, 0] > 100
    m = Mesh()
    signage._speed_and_places(m, rs, idx, lambda x, y: 500.0, [])
    assert "rs_sign" not in m.parts                        # 50/80 general limits are not signed


def test_speed_sign_for_mapped_limit(way, region_all):
    from irlmap.sources.osm import Way
    from irlmap.scene import signage
    rs = R.build([Way(1, {"highway": "secondary"}, np.array([[0, 0], [100, 0], [200, 0.0]])),
                  Way(2, {"highway": "secondary", "maxspeed": "60"}, np.array([[200, 0], [300, 0], [400, 0.0]]))],
                 region_all)
    idx = R.profiles(rs, Dem(), log=lambda m: None)
    m = Mesh()
    n, _ = signage._speed_and_places(m, rs, idx, lambda x, y: 500.0, [])
    assert n >= 1 and "rs_sign" in m.parts


def test_giveway_line_spans_unmarked_side_road(way, region_all):
    from irlmap.sources.osm import Way
    from irlmap.scene import signage
    rs = R.build([Way(1, {"highway": "primary"}, np.array([[0, 0], [100, 0], [200, 0.0]])),
                  Way(3, {"highway": "residential"}, np.array([[140, 40], [140, 20], [140, 0.0]]))], region_all)
    idx = R.profiles(rs, Dem(), log=lambda m: None)
    m = Mesh()
    signage._giveway(m, rs, idx, lambda x, y: 500.0, [])
    P = np.array(m.parts["rs_paint"].positions)
    side = rs[1]
    assert P[:, 0].max() - P[:, 0].min() >= 2 * side.hw - 1.6   # across the whole side road


# -- traffic islands --------------------------------------------------------------------------------
def test_island_rebuilt_on_centre_line(way, region_all):
    from irlmap.scene import signage
    rs, idx = _scene(way, region_all, highway="secondary")
    r = rs[0]
    # surveyed island slanted across the right lane
    poly = [(np.array([[90.0, -2.5], [110.0, -0.5], [110.0, 0.8], [90.0, -1.2], [90.0, -2.5]]), [])]
    assert R.island_room(rs, poly) == 1
    assert len(r.isles) == 1
    s, xy, left, h, lines = R.isle_axis(r, r.isles[0])
    assert np.allclose(xy[:, 1], 0.0, atol=1e-6)           # on the centre line
    assert h.max() <= R.ISLAND_W[1] / 2 + 1e-9
    assert r.hw + r.flare.max() >= h.max() + R.ISLAND_LANE - 1e-6
    R.assign_markings(rs)
    near = np.abs(r.pts[:, 0] - 100) < 15
    if r.mark is not None:
        assert all(m.startswith("no") for m in r.mark[near])
    idx = R.SegmentIndex(rs)
    m = Mesh()
    assert signage._isles(m, rs, idx, lambda x, y: 500.0) == 1
    assert {"rs_paint", "rs_bollard", "sw_curb"} <= set(m.parts)
    isl = np.array(m.parts[[k for k in m.parts if k.startswith("rs_island")][0]].positions)
    assert np.abs(isl[:, 1]).max() <= R.ISLAND_W[1] / 2 + 1e-6


def test_ai_line_keeps_right_of_island(way, region_all):
    from irlmap.export import ailine
    rs, idx = _scene(way, region_all)
    poly = [(np.array([[90.0, -1.0], [110.0, -1.0], [110.0, 1.0], [90.0, 1.0], [90.0, -1.0]]), [])]
    R.island_room(rs, poly)
    xy = np.column_stack([np.arange(0, 200.0, 2.0), np.zeros(100)])
    lo = ailine.island_bounds(rs, xy)
    at = np.abs(xy[:, 0] - 100) < 8
    assert np.isfinite(lo[at]).all() and (lo[at] > 1.0).all()
    assert not np.isfinite(lo[xy[:, 0] < 50]).any()


# -- facades ----------------------------------------------------------------------------------------
def _wall(x0, x1, y, z0, z1):
    return np.array([[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]], float)


def test_wall_lines_drop_duplicates():
    from irlmap.scene import buildings as B
    lines = B._wall_lines([_wall(0, 10, 0.0, 500, 506), _wall(0, 10, 0.25, 500, 506)])
    assert len(lines) == 1


def test_wall_lines_only_where_there_is_wall():
    from irlmap.scene import buildings as B
    # a house (0..8, 6 m high) and an upper floor on posts beside it (8..14, wall from 3 m up only)
    lines = B._wall_lines([_wall(0, 8, 0.0, 500, 506), _wall(8, 14, 0.0, 503, 506)])
    assert len(lines) == 1
    a, b, zb, ze = lines[0]
    assert max(a[0], b[0]) <= 8.0 + 1e-6


# -- petrol stations, bus stop huts -----------------------------------------------------------------
def test_fuel_station_canopy_and_pumps(way, region_all):
    from irlmap.scene import barriers
    from irlmap.sources.osm import Area
    rs, idx = _scene(way, region_all)
    ring = np.array([[90.0, 12], [106, 12], [106, 22], [90, 22], [90, 12]])
    areas = [Area(1, {"amenity": "fuel", "building": "roof"}, [ring])]
    m = barriers.build([], [], rs, idx, lambda x, y: 500.0, log=lambda s: None, areas=areas)
    assert "fs_canopy" in m.parts and "fs_pump" in m.parts
    can = np.array(m.parts["fs_canopy"].positions)
    assert can[:, 2].min() == pytest.approx(500.03 + barriers.CANOPY_H, abs=1e-6)
    assert (can[:, 1] > rs[0].hw).all()


def test_small_hut_at_bus_stop_dropped():
    from irlmap.scene import barriers
    from irlmap.sources.osm import Area
    hut = np.array([[0.0, 5], [4, 5], [4, 7], [0, 7], [0, 5]])
    house = np.array([[0.0, 20], [12, 20], [12, 30], [0, 30], [0, 20]])
    areas = [Area(1, {"building": "yes"}, [hut]), Area(2, {"building": "yes"}, [house])]
    n = barriers.drop_stop_huts(areas, [(1, {"highway": "bus_stop"}, np.array([2.0, 3.0]))])
    assert n == 1 and len(areas) == 1 and areas[0].id == 2
