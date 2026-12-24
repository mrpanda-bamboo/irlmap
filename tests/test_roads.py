"""Road network from OSM tags: widths, lanes, surfaces, centrelines, smoothing, streets."""
import math

import numpy as np
import pytest

from irlmap.scene import roads as R


def _arc(radius, deg, n):
    a = np.radians(np.linspace(0, deg, n))
    return np.column_stack([radius * np.sin(a), radius * (1 - np.cos(a))])


def _curvature_radius(pts):
    d1 = np.gradient(pts, axis=0)
    d2 = np.gradient(d1, axis=0)
    k = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-12)
    return 1 / np.maximum(k, 1e-9)


# -- tags -> width / lanes / surface -------------------------------------------------
def test_default_widths_by_class(way, region_all):
    line = [[0, 0], [50, 0], [100, 0]]
    for hw, (w, *_rest) in R.ROAD_CLASSES.items():
        rs = R.build([way(line, highway=hw)], region_all)
        assert rs and rs[0].width == w, hw


def test_width_tag_wins(way, region_all):
    rs = R.build([way([[0, 0], [100, 0]], width="6.4")], region_all)
    assert rs[0].width == pytest.approx(6.4)


@pytest.mark.parametrize("tag,expect", [("4,5", 4.5), ("5 m", 5.0), ("7.0m", 7.0)])
def test_width_tag_formats(way, region_all, tag, expect):
    rs = R.build([way([[0, 0], [100, 0]], width=tag)], region_all)
    assert rs[0].width == pytest.approx(expect)


def test_lanes_set_width(way, region_all):
    rs = R.build([way([[0, 0], [100, 0]], highway="primary", lanes="4")], region_all)
    assert rs[0].width == pytest.approx(4 * 3.2 + 0.6)
    assert rs[0].lanes == 4


def test_unpaved_track_is_gravel(way, region_all):
    rs = R.build([way([[0, 0], [100, 0]], highway="track")], region_all)
    assert rs[0].surface == "gravel" and not rs[0].marked
    rs = R.build([way([[0, 0], [100, 0]], highway="track", surface="asphalt")], region_all)
    assert rs[0].surface == "asphalt"
    rs = R.build([way([[0, 0], [100, 0]], highway="residential", surface="gravel")], region_all)
    assert rs[0].surface == "gravel"


def test_private_and_area_dropped(way, region_all):
    assert R.build([way([[0, 0], [100, 0]], access="private")], region_all) == []
    assert R.build([way([[0, 0], [100, 0], [100, 100], [0, 0]], highway="pedestrian")], region_all) == []
    assert R.build([way([[0, 0], [100, 0], [100, 50], [0, 0]], highway="service", area="yes")], region_all) == []


def test_oneway_reverse_flips_direction(way, region_all):
    rs = R.build([way([[0, 0], [100, 0]], oneway="-1")], region_all)
    assert rs[0].oneway and rs[0].pts[0, 0] > rs[0].pts[-1, 0]


def test_roundabout_ring_width_scales(way, region_all):
    a = np.linspace(0, 2 * np.pi, 33)
    ring = np.column_stack([12 * np.cos(a), 12 * np.sin(a)])
    ring[-1] = ring[0]
    rs = R.build([way(ring, highway="primary", junction="roundabout")], region_all)
    assert rs[0].ring and rs[0].oneway
    assert rs[0].width <= 0.62 * 12 + 1e-6     # the island stays an island


def test_merge_open_roundabout_pieces(way, region_all):
    a = np.linspace(0, 2 * np.pi, 41)
    ring = np.column_stack([15 * np.cos(a), 15 * np.sin(a)])
    ring[-1] = ring[0]
    pieces = [way(ring[0:11], 1, junction="roundabout"), way(ring[10:21], 2, junction="roundabout"),
              way(ring[20:31], 3, junction="roundabout"), way(ring[30:41], 4, junction="roundabout")]
    rs = R.build(pieces, region_all)
    assert len(rs) == 1 and rs[0].ring


@pytest.mark.parametrize("tags,expect", [
    ({"sidewalk": "both"}, "both"), ({"sidewalk": "separate"}, "both"), ({"sidewalk": "none"}, "no"),
    ({"sidewalk:left": "yes"}, "left"), ({"sidewalk:right": "yes", "sidewalk:left": "no"}, "right"), ({}, ""),
])
def test_sidewalk_tag(tags, expect):
    assert R._sidewalk_tag(tags) == expect


def test_sidewalk_tag_reversed_oneway():
    assert R._sidewalk_tag({"sidewalk": "left"}, reverse=True) == "right"


# -- centreline geometry ------------------------------------------------------------
def test_resample_spacing():
    p = R.resample(np.array([[0, 0], [10, 0], [10, 7.0]]), 1.0)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    assert np.allclose(seg, seg.mean(), atol=1e-6) and abs(seg.mean() - 1.0) < 0.06


def test_spline_keeps_osm_nodes():
    nodes = np.array([[0, 0], [20, 5], [40, 0], [60, 10.0]])
    s = R.spline(nodes)
    for n in nodes:
        assert np.linalg.norm(s - n, axis=1).min() < 1e-6


def test_spline_no_overshoot_on_straight():
    s = R.spline(np.array([[0, 0], [10, 0], [30, 0], [31, 0.0]]))
    assert np.abs(s[:, 1]).max() < 1e-9


def test_sparse_curve_radius_preserved(way, region_all):
    """A 60 m radius bend mapped with nodes every ~15 m (typical OSM) should come out with roughly
    the real radius: too tight = harder corner than in reality, too wide = corner cut."""
    nodes = _arc(60, 90, 7)
    r = R.build([way(nodes)], region_all)[0]
    mid = r.pts[len(r.pts) // 4: 3 * len(r.pts) // 4]
    rad = np.median(_curvature_radius(mid))
    assert 50 < rad < 72, rad
    # and the line stays on the real arc (offset from the true circle)
    d = np.abs(np.linalg.norm(r.pts - [0, 60], axis=1) - 60)
    assert d.max() < 0.6, d.max()


def test_hairpin_not_cut(way, region_all):
    """Swiss pass hairpin (r = 12 m) drawn with 5 nodes: the 2.5 m smoothing must not widen it much."""
    nodes = _arc(12, 180, 6)
    r = R.build([way(nodes, highway="secondary")], region_all)[0]
    d = np.linalg.norm(r.pts - [0, 12], axis=1)
    assert d.min() > 12 - 1.5 and d.max() < 12 + 0.8, (d.min(), d.max())


def test_smooth_line_keeps_ends():
    p = np.column_stack([np.arange(50.0), np.sin(np.arange(50.0))])
    s = R.smooth_line(p, 2.5)
    assert np.allclose(s[0], p[0]) and np.allclose(s[-1], p[-1])


def test_smooth_closed_is_closed():
    a = np.linspace(0, 2 * np.pi, 60)
    ring = np.column_stack([np.cos(a), np.sin(a)]) * 20
    ring[-1] = ring[0]
    s = R.smooth_closed(ring, 2.5)
    assert np.allclose(s[0], s[-1])


# -- height profiles -------------------------------------------------------------------
def test_whittaker_keeps_straight_slope():
    d = np.linspace(400, 460, 300)            # 20 % grade
    assert np.allclose(R.whittaker(d, 1e5), d, atol=1e-6)


def test_whittaker_removes_dem_noise():
    rng = np.random.default_rng(0)
    true = 500 + 8 * np.sin(np.arange(400) / 60)
    z = R.whittaker(true + rng.normal(0, 0.15, 400), (120 / (2 * np.pi)) ** 4)
    err = np.abs(z - true)
    assert err[30:-30].max() < 0.15          # interior: noise gone, shape kept
    assert err.max() < 0.4                   # ends drift a little (free ends of a street)
    assert np.abs(np.diff(z, 2)).max() < 0.01        # no wheel-sized bumps left


def test_whittaker_keeps_real_crest():
    """A real 2 m crest over 80 m (Kuppe) must survive the profile smoothing for a secondary road."""
    x = np.arange(600.0)
    true = 500 + 2.0 * np.exp(-((x - 300) / 40) ** 2)
    lam = (R.PROFILE_WAVE[7] / (2 * np.pi)) ** 4
    z = R.whittaker(true, lam)
    assert z.max() - 500 > 1.2, f"crest flattened to {z.max() - 500:.2f} m"


def test_cross_section_camber_and_oneway():
    r = R.Road(1, "secondary", np.array([[0, 0], [10, 0.0]]), 7.0, 2, False, False, "asphalt", 7, True)
    r.z = np.array([100.0, 100.0])
    assert r.surface_z(0, 0.5, 0.0) == pytest.approx(100.0)
    assert r.surface_z(0, 0.5, 3.5) == pytest.approx(100 - 0.02 * 3.5)
    assert r.surface_z(0, 0.5, 10) == pytest.approx(100 - 0.02 * 3.5)     # edge height carries on
    r.oneway = True
    assert r.surface_z(0, 0.5, 3.5) == pytest.approx(100.0)


def test_no_superelevation_in_curves(way, region_all):
    """Documents a realism gap: a 60 m bend gets the same 2 % roof camber as a straight; real Swiss
    roads bank towards the inside of a bend (one-sided cross fall, up to ~7 %)."""
    r = R.build([way(_arc(60, 90, 12))], region_all)[0]
    r.z = np.full(len(r.pts), 100.0)
    i = len(r.pts) // 2
    inside, outside = r.surface_z(i, 0, 3.0), r.surface_z(i, 0, -3.0)   # left = inside of this bend
    assert inside == pytest.approx(outside)          # symmetric: no banking


# -- streets ---------------------------------------------------------------------------
def test_chains_join_pieces(way, region_all):
    rs = R.build([way([[0, 0], [100, 0]], 1, name="Hauptstrasse"),
                  way([[100, 0], [200, 0]], 2, name="Hauptstrasse"),
                  way([[100, 0], [100, 80]], 3, highway="residential")], region_all)
    ch = R.chains(rs)
    sizes = sorted(len(c) for c in ch)
    assert sizes == [1, 2]


def test_unify_widths_per_street(way, region_all):
    rs = R.build([way([[0, 0], [300, 0]], 1, name="A", width="7"),
                  way([[300, 0], [400, 0]], 2, name="A")], region_all)
    R.unify_widths(rs)
    assert rs[0].width == rs[1].width == pytest.approx(7.0)


def test_fit_widths_between_houses(way, region_all):
    rs = R.build([way([[0, 0], [100, 0]], highway="secondary")], region_all)   # 7 m default
    houses = [np.array([[x, 2.4], [x + 8, 2.4], [x + 8, 12], [x, 12]]) for x in range(0, 100, 10)] + \
             [np.array([[x, -2.4], [x, -12], [x + 8, -12], [x + 8, -2.4]]) for x in range(0, 100, 10)]
    assert R.fit_widths(rs, houses) == 1
    assert rs[0].width < 4.8


def test_road_material_names(way, region_all):
    rs = R.build([way([[0, 0], [100, 0]], highway="secondary"),
                  way([[0, 10], [100, 10]], highway="residential"),
                  way([[0, 20], [100, 20]], highway="track")], region_all)
    assert R.road_material(rs[0]).startswith("road_2way_w")
    assert R.road_material(rs[1]).startswith("road_plain_w")
    assert R.road_material(rs[2]) == "road_gravel"


def test_single_lane_two_way_has_no_centre_line(way, region_all):
    r = R.build([way([[0, 0], [100, 0]], highway="tertiary", lanes="1")], region_all)[0]
    assert not R.road_material(r).startswith("road_2way")


# -- Swiss markings ---------------------------------------------------------------------
def _marked(pts, z=None, urban=False, **tags):
    from irlmap.sources.osm import Way
    tags.setdefault("highway", "secondary")
    r = R.build([Way(1, tags, np.asarray(pts, float))], type("G", (), {"contains": lambda s, x, y: np.ones(np.shape(x), bool)})())[0]
    r.z = np.full(len(r.pts), 500.0) if z is None else z(r.pts)
    r.urban = np.full(len(r.pts), urban)
    R.assign_markings([r])
    return r


def test_markings_rural_straight_dashed_with_edges():
    r = _marked([[0, 0], [1500, 0]])
    assert set(r.mark) == {"d6e1c0"}
    assert R.road_material(r, r.mark[0]).endswith("_md6e1c0")


def test_markings_urban_short_dashes_no_edges():
    r = _marked([[0, 0], [800, 0]], urban=True)
    assert set(r.mark) == {"d3e0c0"}


def test_markings_safety_line_in_blind_bend():
    """A 50 m radius bend (no overtaking sight) gets a Sicherheitslinie with Vorwarnlinien before it."""
    straight1 = np.column_stack([np.linspace(-600, 0, 61), np.zeros(61)])
    a = np.radians(np.linspace(0, 120, 25))
    bend = np.column_stack([50 * np.sin(a), 50 * (1 - np.cos(a))])
    end = bend[-1] + np.outer(np.linspace(0, 600, 61), [np.cos(np.radians(120)), np.sin(np.radians(120))])
    r = _marked(np.vstack([straight1, bend[1:], end[1:]]))
    codes = [m[:2] for m in r.mark]
    assert "sl" in codes and "vw" in codes and codes[0] == "d6" and codes[-1] == "d6"
    first_sl, first_vw = codes.index("sl"), codes.index("vw")
    assert first_vw < first_sl


def test_markings_safety_line_over_crest():
    def crest(p):
        return 500 + 12 * np.exp(-((p[:, 0] - 700) / 120) ** 2)
    r = _marked([[0, 0], [1400, 0]], z=crest)
    s = np.arange(len(r.pts))
    codes = np.array([m[:2] for m in r.mark])
    assert "sl" in codes[(s > 600) & (s < 800)]
    assert codes[0] == "d6"


def test_cycle_lane_tag():
    r = _marked([[0, 0], [500, 0]], urban=True, **{"cycleway:right": "lane"})
    assert r.cycle == "right" and set(r.mark) == {"d3e0cr"}


# -- superelevation------------------- ---------------------------------------------
def _banked(way, region_all, pts, **tags):
    rs = R.build([way(pts, **tags)], region_all)
    R.superelevate(rs)
    return rs[0]


def _left_curve():
    """200 m straight, a 90 deg left bend of R = 120 m, 200 m straight."""
    straight = np.column_stack([np.linspace(-200, 0, 41), np.zeros(41)])
    arc = _arc(120, 90, 60)[1:]
    out = np.column_stack([np.full(40, 120.0), 120 + np.linspace(5, 200, 40)])
    return np.r_[straight, arc, out]


def test_curve_banks_towards_inside(way, region_all):
    r = _banked(way, region_all, _left_curve())
    assert r.bank is not None
    mid = np.argmin(np.linalg.norm(r.pts - [120 * math.sin(math.pi / 4), 120 * (1 - math.cos(math.pi / 4))], axis=1))
    assert r.bank[mid] == pytest.approx(-R.BANK_MAX, abs=0.01)       # left (inside) lower, 7 %
    assert abs(r.bank[np.argmin(np.abs(r.pts[:, 0] + 190))]) < 0.004  # long straight: roof profile
    assert np.abs(np.diff(r.bank)).max() < 0.01                       # smooth twist, no step


def test_banked_section_is_one_plane(way, region_all):
    r = _banked(way, region_all, _left_curve())
    r.z = np.full(len(r.pts), 500.0)
    mid = int(np.argmax(np.abs(r.bank)))
    off = np.array([[-r.hw, -r.hw / 2, 0.0, r.hw / 2, r.hw]])
    z = r.cross_z(np.array([mid]), off)[0]
    assert np.allclose(np.diff(z) / np.diff(off[0]), r.bank[mid], atol=1e-9)   # no crown left
    assert z[0] > z[-1]                                    # right (outer) edge higher than left
    assert r.surface_z(mid, 0.0, r.hw) == pytest.approx(z[-1])


def test_bank_mirrors_for_right_bend_and_reversed_way(way, region_all):
    p = _left_curve()
    right = _banked(way, region_all, p * [1, -1])
    rev = _banked(way, region_all, p[::-1])
    i = int(np.argmax(np.abs(right.bank)))
    assert right.bank[i] > 0.05
    # the same bend drawn the other way round is a right bend: the bank keeps the same side down
    assert rev.bank[::-1][int(np.argmax(np.abs(rev.bank[::-1])))] > 0.05


def test_bank_limits_urban_slow_and_tracks(way, region_all):
    r = _banked(way, region_all, _left_curve())
    assert np.abs(r.bank).max() <= R.BANK_MAX + 1e-9
    rs = R.build([way(_left_curve())], region_all)
    rs[0].urban = np.ones(len(rs[0].pts), bool)
    R.superelevate(rs)
    assert np.abs(rs[0].bank).max() <= R.BANK_URBAN + 1e-9
    for tags in ({"maxspeed": "30"}, {"highway": "track"}, {"highway": "service"}):
        rs = R.build([way(_left_curve(), **tags)], region_all)
        R.superelevate(rs)
        assert rs[0].bank is None or not np.any(rs[0].bank), tags


def test_gentle_bend_keeps_camber(way, region_all):
    """R = 2000 m at 80 km/h needs less than the 2 % camber: no superelevation."""
    r = _banked(way, region_all, _arc(2000, 10, 200))
    assert r.bank is None or not np.any(r.bank)


def test_bank_off_on_bridges(way, region_all):
    rs = R.build([way(_left_curve(), bridge="yes", layer="1")], region_all)
    R.superelevate(rs)
    assert rs[0].bank is None or not np.any(rs[0].bank)


# -- widths: OSM width tags and the cadastral survey ---------------------------------
def test_width_carriageway_beats_width(way, region_all):
    rs = R.build([way([[0, 0], [100, 0]], width="10", **{"width:carriageway": "6.2"})], region_all)
    assert rs[0].width == pytest.approx(6.2) and rs[0].width_src == "carriageway"


def test_est_width_used(way, region_all):
    rs = R.build([way([[0, 0], [100, 0]], est_width="5.5")], region_all)
    assert rs[0].width == pytest.approx(5.5) and rs[0].width_src == "est"


def test_cycle_lanes_widen_default(way, region_all):
    rs = R.build([way([[0, 0], [100, 0]], **{"cycleway:both": "lane"})], region_all)
    assert rs[0].width == pytest.approx(7.0 + 2 * R.CYCLE_LANE)


def _street_poly(y0, y1, x0=-20, x1=320):
    return (np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], float), [])


def test_av_width_from_surveyed_street(way, region_all):
    rs = R.build([way([[0, 0], [150, 0], [300, 0]])], region_all)
    # surveyed asphalt 6.0 m wide, the OSM line 0.8 m off its middle
    n = R.av_widths(rs, [_street_poly(-2.2, 3.8)])
    assert n == 1 and rs[0].width_src == "av"
    assert rs[0].width == pytest.approx(6.0, abs=0.3)


def test_av_ignores_bays_and_holes(way, region_all):
    rs = R.build([way([[0, 0], [300, 0]])], region_all)
    bay = (np.array([[100, 0], [130, 0], [130, 8], [100, 8], [100, 0]], float), [])
    R.av_widths(rs, [_street_poly(-3, 3), bay])
    assert rs[0].width == pytest.approx(6.0, abs=0.3)          # the parking bay does not count
    rs = R.build([way([[0, 0], [300, 0]])], region_all)
    hole = np.array([[-20, 2.5], [320, 2.5], [320, 20], [-20, 20], [-20, 2.5]], float)
    R.av_widths(rs, [(np.array([[-20, -3], [320, -3], [320, 20], [-20, 20], [-20, -3]], float), [hole])])
    assert rs[0].width == pytest.approx(5.5, abs=0.3)          # a hole (block) ends the street


def test_av_needs_coverage_and_keeps_carriageway_tag(way, region_all):
    rs = R.build([way([[0, 0], [300, 0]])], region_all)
    assert R.av_widths(rs, [_street_poly(-3, 3, x1=60)]) == 0 and rs[0].width_src == "default"
    rs = R.build([way([[0, 0], [300, 0]], **{"width:carriageway": "5.0"})], region_all)
    R.av_widths(rs, [_street_poly(-4, 4)])
    assert rs[0].width == pytest.approx(5.0)


def test_av_width_survives_fit_widths(way, region_all):
    rs = R.build([way([[0, 0], [300, 0]])], region_all)
    R.av_widths(rs, [_street_poly(-4, 4)])
    houses = [np.array([[x, 4.5], [x + 8, 4.5], [x + 8, 12], [x, 12], [x, 4.5]]) for x in range(0, 300, 12)]
    assert R.fit_widths(rs, houses) == 0 and rs[0].width == pytest.approx(8.0, abs=0.3)


def test_bus_stop_zigzag(way, region_all):
    """A bus stop node beside a road: yellow zigzag along that kerb, within the carriageway."""
    from irlmap.scene import signage
    from irlmap.mesh import Mesh

    class Dem:
        def sample(self, x, y):
            return np.full(np.shape(x), 500.0)
    rs = R.build([way([[0, 0], [100, 0], [200, 0]], highway="secondary")], region_all)
    idx = R.profiles(rs, Dem(), log=lambda m: None)
    m = Mesh()
    nodes = [(1, {"highway": "bus_stop"}, np.array([100.0, -5.0])),
             (2, {"highway": "bus_stop"}, np.array([104.0, -5.0])),    # same stop, second node
             (3, {"highway": "bus_stop"}, np.array([100.0, 40.0]))]    # far from any road
    assert signage._bus_stops(m, rs, idx, nodes) == 1
    pos = np.array(m.parts["rs_paint_yellow"].positions)
    assert pos[:, 1].max() < 0 and pos[:, 1].min() > -rs[0].hw          # right-hand side, on the road
    assert 75 < pos[:, 0].min() and pos[:, 0].max() < 125
    assert np.all(pos[:, 2] > 500 - R.CAMBER * rs[0].hw)                 # on the surface, not under it


def test_paving_meets_road_edge_in_a_cut(way, region_all):
    """Road 0.6 m below the ground beside it: the paving next to the edge starts at the edge height
    (no ledge standing over the road), and reaches the ground further out."""
    from irlmap.scene import paved

    class Dem:
        def sample(self, x, y):
            return np.full(np.shape(x), 500.0)
    rs = R.build([way([[0, 0], [100, 0], [200, 0]], highway="secondary")], region_all)
    idx = R.profiles(rs, Dem(), log=lambda m: None)
    edge = 500.0 - R.CAMBER * rs[0].hw
    pts = np.array([[100.0, -(rs[0].hw + 0.1)], [100.0, -(rs[0].hw + 0.5)], [100.0, -(rs[0].hw + 9.0)]])
    z = paved._heights(pts, lambda x, y: 500.6, rs, idx)
    assert abs(z[0] - edge) < 0.05 and z[1] < edge + 0.12
    assert z[2] == pytest.approx(500.6 + paved.LIFT, abs=0.01)


# -- walls, hedges, fences, shelters, hydrants ---------------------------------------
def _flat_scene(way, region_all):
    class Dem:
        def sample(self, x, y):
            return np.full(np.shape(x), 500.0)
    rs = R.build([way([[0, 0], [100, 0], [200, 0]], highway="secondary")], region_all)
    idx = R.profiles(rs, Dem(), log=lambda m: None)
    return rs, idx, (lambda x, y: 500.0)


def test_barriers_built_and_kept_off_the_road(way, region_all):
    from irlmap.scene import barriers
    from irlmap.sources.osm import Way
    rs, idx, ground = _flat_scene(way, region_all)
    ways = [Way(10, {"barrier": "wall", "height": "1.8"}, np.array([[20.0, 8], [80, 8]])),
            Way(11, {"barrier": "hedge"}, np.array([[20.0, -8], [80, -8]])),
            # a fence drawn across the road: only the parts beside it are built
            Way(12, {"barrier": "fence"}, np.array([[150.0, -20], [150, 20]]))]
    nodes = [(1, {"highway": "bus_stop", "shelter": "yes"}, np.array([120.0, -6])),
             (2, {"emergency": "fire_hydrant"}, np.array([60.0, 6])),
             (3, {"emergency": "fire_hydrant"}, np.array([60.0, 0]))]      # on the road: skipped
    m = barriers.build(ways, nodes, rs, idx, ground, log=lambda s: None)
    for mat in ("bw_wall", "bw_hedge", "bw_fence", "bw_glass", "bw_hydrant", "rs_metal"):
        assert mat in m.parts and m.parts[mat].indices, mat
    wall = np.array(m.parts["bw_wall"].positions)
    assert wall[:, 2].max() == pytest.approx(501.8) and wall[:, 2].min() == pytest.approx(499.7)
    hw = rs[0].hw
    for mat, part in m.parts.items():
        p = np.array(part.positions)
        assert not (np.abs(p[:, 1]) < hw + barriers.CLEAR - 0.06).any(), mat
    hyd = np.array(m.parts["bw_hydrant"].positions)
    assert np.all(np.hypot(hyd[:, 0] - 60, hyd[:, 1] - 6) < 0.4)        # one hydrant, the one beside it
    glass = np.array(m.parts["bw_glass"].positions)
    assert glass[:, 1].max() < -hw and glass[:, 1].min() > -hw - 5         # shelter beside the kerb


def test_barrier_textures():
    from irlmap.scene import barriers
    f = np.asarray(barriers.fence_texture())
    assert f.shape[2] == 4 and 0.05 < (f[..., 3] > 0).mean() < 0.5
    assert barriers.hedge_texture().size == (512, 512) and barriers.wall_texture().size == (512, 512)


# -- signage: plates, speed signs, give-way, lamps, paint ------------------------------------------
def test_sign_plate_reads_left_to_right():
    """Looking at the front of a plate, texture u grows to the right (it was mirrored)."""
    from irlmap.scene import signage
    from irlmap.mesh import Mesh
    m = Mesh()
    facing = np.array([0.0, -1.0])              # front faces south: the viewer looks north
    signage._plate(m, "rs_sign", np.array([0.0, 0.0]), 2.0, facing, 1.0, 1.0, (0.0, 0.0, 1.0, 1.0))
    part = m.parts["rs_sign"]
    pos, uv = np.array(part.positions), np.array(part.uvs)
    # the viewer looking north has east (+x) on the right: u must grow with x
    assert np.corrcoef(pos[:, 0], uv[:, 0])[0, 1] > 0.99


def test_speed_signs_follow_built_up_area(way, region_all):
    from irlmap.scene import signage
    from irlmap.mesh import Mesh
    rs, idx, ground = _flat_scene(way, region_all)
    r = rs[0]
    r.urban = r.pts[:, 0] > 100                  # village from x = 100
    m = Mesh()
    n, names = signage._speed_and_places(m, rs, idx, lambda x, y: 500.0, [("Bergdorf", np.array([150.0, 30.0]))])
    assert n >= 2 and names == ["Bergdorf"]    # Ortstafel entering, end sign leaving (both directions)
    assert "rs_places" in m.parts


def test_no_giveway_dashes_at_driveways(way, region_all):
    from irlmap.scene import signage
    from irlmap.mesh import Mesh
    from irlmap.sources.osm import Way

    class Dem:
        def sample(self, x, y):
            return np.full(np.shape(x), 500.0)
    rs = R.build([Way(1, {"highway": "secondary"}, np.array([[0, 0], [100, 0], [200, 0.0]])),
                  Way(2, {"highway": "service"}, np.array([[60, 30], [60, 15], [60, 0.0]])),
                  Way(3, {"highway": "residential"}, np.array([[140, 40], [140, 20], [140, 0.0]]))], region_all)
    idx = R.profiles(rs, Dem(), log=lambda m: None)
    m = Mesh()
    signage._giveway(m, rs, idx, lambda x, y: 500.0, [])
    paint = np.array(m.parts["rs_paint"].positions) if "rs_paint" in m.parts else np.zeros((0, 3))
    assert not (np.abs(paint[:, 0] - 60) < 3).any()          # driveway: nothing
    assert (np.abs(paint[:, 0] - 140) < 3).any()             # street onto the main road: Wartelinie


def test_lamp_head_is_closed_and_attached():
    from irlmap.scene import signage
    from irlmap.mesh import Mesh
    m = Mesh()
    signage._lamp(m, np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 500.0)
    head = np.array(m.parts["rs_tl_body"].positions)
    arm = np.array(m.parts["rs_metal"].positions)
    assert arm[:, 0].max() >= head[:, 0].min() - 1e-6          # the arm reaches the head
    assert len(m.parts["rs_tl_body"].indices) >= 12              # 6 faces (closed box)
    assert np.array(m.parts["rs_lamp"].positions)[:, 2].max() < head[:, 2].min() + 1e-6 + 0.0


def test_paint_lies_on_drawn_mesh(way, region_all):
    """Paint follows the road triangles as written (also across the crown), PAINT above them."""
    from irlmap.scene import signage
    from irlmap.mesh import Mesh
    rs, idx, ground = _flat_scene(way, region_all)
    m = Mesh()
    hw = rs[0].hw
    assert signage._paint_quad(m, "rs_paint", rs, idx, [np.array([50.0, -hw + 0.3]), np.array([50.0, hw - 0.3]),
                                                       np.array([50.5, hw - 0.3]), np.array([50.5, -hw + 0.3])])
    pos = np.array(m.parts["rs_paint"].positions)
    drawn = signage._drawn(rs, idx).height(pos[:, :2])
    assert np.allclose(pos[:, 2] - drawn, signage.PAINT, atol=2e-3)
    assert pos[:, 2].max() - pos[:, 2].min() > 0.05             # the crown is followed


def test_island_in_single_way_gets_room(way, region_all):
    rs, idx, ground = _flat_scene(way, region_all)
    r = rs[0]
    hw = r.hw
    isl = (np.array([[95, -1.0], [105, -1.0], [105, 1.0], [95, 1.0], [95, -1.0]]), [])
    beside = (np.array([[40, hw + 0.5], [50, hw + 0.5], [50, hw + 2.5], [40, hw + 2.5], [40, hw + 0.5]]), [])
    assert R.island_room(rs, [isl, beside]) == 1
    i = int(np.argmin(np.abs(r.pts[:, 0] - 100)))
    # 3.0 m free on both sides of the 2 m island: half width at least 1 + 3
    assert r.hw + r.flare[i] >= 1.0 + R.ISLAND_LANE - 1e-6
    far = int(np.argmin(np.abs(r.pts[:, 0] - 150)))
    assert r.island[far] == 0 and r.island[int(np.argmin(np.abs(r.pts[:, 0] - 45)))] == 0
    assert np.abs(np.diff(r.island)).max() < 0.3                       # tapered, no step


def test_osm_guard_rails_snap_to_road_edge(way, region_all):
    """A guard rail mapped 1.5 m off: built RAIL_OFF beyond the edge, on the side it was mapped, and
    the guessed rails are not added."""
    from irlmap.scene import roadside
    from irlmap.sources.osm import Way
    rs, idx, ground = _flat_scene(way, region_all)
    hw = rs[0].hw
    rail = Way(50, {"barrier": "guard_rail"}, np.array([[30.0, -(hw + 1.5)], [90.0, -(hw + 1.5)]]))
    m = roadside.build(rs, idx, lambda x, y: 499.0, [], None, log=lambda s: None, osm_ways=[rail])
    from irlmap.scene import guardrails
    g = type(m)()
    guardrails.build(g, rs, idx, lambda x, y: 499.0, osm=m.osm_rails, log=lambda s: None)
    p = np.array(g.parts["rs_rail"].positions)
    mid = p[(p[:, 0] > 42) & (p[:, 0] < 78)]
    assert np.abs(mid[:, 1] + hw + guardrails.OFF).max() < 0.12      # (the wave stands 7 cm out)
    assert p[:, 0].min() >= 29 and p[:, 0].max() <= 91


def test_parking_stalls_and_bays(way, region_all):
    from irlmap.scene import signage
    from irlmap.mesh import Mesh
    from irlmap.sources.osm import Area

    class Dem:
        def sample(self, x, y):
            return np.full(np.shape(x), 500.0)
    rs = R.build([way([[0, 0], [100, 0], [200, 0]], **{"parking:right": "lane"})], region_all)
    assert rs[0].parking == {"right": "lane"}
    idx = R.profiles(rs, Dem(), log=lambda m: None)
    pave = Mesh()
    pave.add_quad("pave_asphalt", [(0, 20, 500.05), (60, 20, 500.05), (60, 60, 500.05), (0, 60, 500.05)], (0, 0, 1),
                  [(0, 0), (1, 0), (1, 1), (0, 1)])

    class Paved:
        mesh = pave

    lot = Area(7, {"amenity": "parking"}, [np.array([[5, 25], [55, 25], [55, 55], [5, 55.0]])])
    m = Mesh()
    stalls, bays = signage._parking(m, rs, idx, [lot], Paved())
    assert stalls > 20 and bays > 10
    p = np.array(m.parts["rs_paint"].positions)
    lotp = p[p[:, 1] > 20]
    assert np.allclose(lotp[:, 2], 500.05 + signage.PAINT, atol=1e-6)
    road = p[p[:, 1] < 10]
    assert road[:, 1].max() < 0 and road[:, 1].min() > -rs[0].hw           # bays on the right, on the road
