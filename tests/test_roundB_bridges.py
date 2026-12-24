"""Round B (bridges): piers keep off roads and tracks below, decks side by side are one surface with one
underside and parapets only outside, stone arches for masonry bridges, rail viaducts and flush tram
rails on road decks, paint never hangs between two levels."""
import numpy as np

from irlmap.mesh import Mesh
from irlmap.scene import bridges as B
from irlmap.scene import railways as RW
from irlmap.scene import roads as R
from irlmap.scene import signage as SG
from irlmap.sources.osm import Way


class _Region:
    def contains(self, x, y):
        return np.ones(np.shape(x), bool)


class Flat:
    def sample(self, x, y):
        return np.full(np.shape(x), 500.0)


class Valley:
    """Ground at 500 m, a 12 m deep valley across y = 0 (|y| < ~60 m)."""
    def sample(self, x, y):
        y = np.asarray(y, float)
        return 500.0 - 12.0 * np.exp(-(y / 40.0) ** 4) + 0.0 * np.asarray(x, float)


def _g(x, y):
    return float(Valley().sample(np.array([x]), np.array([y]))[0])


def W(i, pts, **t):
    t.setdefault("highway", "secondary")
    return Way(i, t, np.asarray(pts, float))


def _street(x, i, name, **bridge_tags):
    return [W(i, [[x, -300], [x, -80]], name=name),
            W(i + 1, [[x, -80], [x, 80]], name=name, bridge="yes", **bridge_tags),
            W(i + 2, [[x, 80], [x, 300]], name=name)]


def _parts(mesh, mat):
    p = mesh.parts.get(mat)
    if p is None or not len(p.positions):
        return np.zeros((0, 3, 3)), np.zeros((0, 3))
    P = np.asarray(p.positions, float).reshape(-1, 3, 3)
    N = np.asarray(p.normals, float).reshape(-1, 3, 3).mean(axis=1)
    return P, N


# -- tags ------------------------------------------------------------------------------------------
def test_bridge_structure_tag():
    assert R.bridge_structure_tag({"bridge": "yes", "bridge:structure": "arch"}) == "stone"
    assert R.bridge_structure_tag({"bridge": "yes", "material": "stone"}) == "stone"
    assert R.bridge_structure_tag({"bridge": "yes", "start_date": "1225"}) == "stone"
    assert R.bridge_structure_tag({"bridge": "yes", "start_date": "1965"}) == ""
    assert R.bridge_structure_tag({"bridge": "yes"}) == ""
    assert R.bridge_structure_tag({"material": "stone"}) == ""          # no bridge


def test_rail_index():
    ri = B.RailIndex([(np.array([[-50.0, 10.0], [50.0, 10.0]]), B.RAIL_CLEAR)])
    hit = ri.hits(np.array([[0.0, 10.0], [0.0, 12.0], [0.0, 14.0], [80.0, 10.0]]))
    assert hit.tolist() == [True, True, False, False]
    assert not B.RailIndex([]).hits(np.array([[0.0, 0.0]])).any()


# -- piers ---------------------------------------------------------------------------------------
def _valley_bridge(**tags):
    rs = R.build(_street(0.0, 1, "Talbruecke", **tags), _Region())
    idx = R.profiles(rs, Valley(), log=lambda m: None)
    return rs, idx


def test_piers_keep_off_roads_and_tracks_below():
    ways = _street(0.0, 1, "Talbruecke") + [W(10, [[-200, 0], [200, 0]], highway="tertiary", name="Talstrasse")]
    rs = R.build(ways, _Region())
    idx = R.profiles(rs, Valley(), log=lambda m: None)
    track = (np.array([[-200.0, 24.0], [200.0, 24.0]]), B.RAIL_CLEAR)
    runs, bottom, below, rails = B.plan(rs, _g, idx, rails=[track])
    under = next(r for r in rs if r.name == "Talstrasse")
    piers = [(run, i, cols) for run in runs for i, cols in run.piers]
    assert len(piers) >= 2
    for run, i, cols in piers:
        y = run.P[i, 1]
        half = max(ha for _, ha, _ in cols)
        assert abs(y) > np.max(under.hw) + B.PIER_CLEAR + half - 0.01, y          # not in the road below
        assert abs(y - 24.0) > B.RAIL_CLEAR + half - 0.01, y                    # not on the track
        assert run.Z[i] - R.DECK - run.g[i] >= B.PIER_MIN_H                       # only where it is high


def test_slim_deck_depth_and_abutment_free_ends():
    rs, idx = _valley_bridge()
    runs, bottom, below, rails = B.plan(rs, _g, idx)
    run = runs[0]
    depth = run.Z - run.bot
    assert depth.min() >= R.DECK - 1e-6 and depth.max() <= B.DEPTH_MAX + 1e-6


def test_stone_bridge_gets_arches_and_stone_piers():
    rs, idx = _valley_bridge(material="stone")
    br = next(r for r in rs if r.bridge)
    assert br.structure == "stone"
    mesh = R.bridge_structures(rs, _g, idx, rails=[])
    runs, bottom, _, _ = B.plan(rs, _g, idx)
    assert runs[0].stone and runs[0].arch.any() and runs[0].piers
    # the soffit rises between the piers: deeper than a slab at the springing, crown near the deck
    assert (runs[0].Z - runs[0].bot).max() > 2.0
    assert "irl_plinth" in mesh.parts and "irl_d_railing" not in mesh.parts


def test_high_deck_edges_get_parapets_on_both_sides():
    rs, idx = _valley_bridge()
    mesh = R.bridge_structures(rs, _g, idx, rails=[])
    P, N = _parts(mesh, "irl_d_railing")
    assert len(P)
    xs = P.reshape(-1, 3)[:, 0]
    assert (xs < -2.0).any() and (xs > 2.0).any()


# -- decks side by side --------------------------------------------------------------------------
def _twin_decks():
    # two 7 m streets side by side (edge to edge), both bridges over the valley
    ways = _street(0.0, 1, "Ost", width="7") + _street(7.0, 10, "West", width="7", )
    ways[1].tags["highway"] = ways[0].tags["highway"] = ways[2].tags["highway"] = "primary"
    rs = R.build(ways, _Region())
    idx = R.profiles(rs, Valley(), log=lambda m: None)
    return rs, idx


def test_deck_groups_lay_the_lesser_deck_onto_the_other():
    rs, idx = _twin_decks()
    a = next(r for r in rs if r.bridge and r.name == "Ost")
    b = next(r for r in rs if r.bridge and r.name == "West")
    lesser = b if R._key(rs, rs.index(b)) < R._key(rs, rs.index(a)) else a
    other = a if lesser is b else b
    mid = np.abs(lesser.pts[:, 1]) < 40
    lesser.z = lesser.z + np.where(mid, 0.25, 0.0)                         # a 25 cm step between them
    lesser.pinned = np.zeros(len(lesser.pts), bool)
    R.deck_groups(rs, R.SegmentIndex(rs, bridges=True))
    zo = np.interp(lesser.pts[mid, 1], other.pts[:, 1], other.z) if other.pts[0, 1] < other.pts[-1, 1] \
        else np.interp(lesser.pts[mid, 1], other.pts[::-1, 1], other.z[::-1])
    # edges meet: the lesser deck's edge takes the other deck's edge height (crown allowed)
    assert np.abs(lesser.z[mid] - zo).max() < 0.12


def test_twin_decks_no_inner_parapet_and_one_underside():
    rs, idx = _twin_decks()
    mesh = R.bridge_structures(rs, _g, idx, rails=[])
    P, N = _parts(mesh, "irl_d_railing")
    xs = P.reshape(-1, 3)[:, 0]
    ys = P.reshape(-1, 3)[:, 1]
    inner = (xs > 1.0) & (xs < 6.0) & (np.abs(ys) < 50)
    assert not inner.any()                                                # no railing between the decks
    assert (xs < -2.0).any() and (xs > 9.0).any()                         # but on both outer edges
    # undersides: no point covered twice at (about) the same height
    P, N = _parts(mesh, "irl_concrete")
    down = P[N[:, 2] < -0.5]
    for q in np.array([[x, y] for x in np.arange(-3.0, 10.0, 0.5) for y in (-20.0, 0.0, 20.0)]):
        zs = []
        for t in down:
            a, b, c = t[:, :2]
            v0, v1, v2 = c - a, b - a, q - a
            den = v0[0] * v1[1] - v1[0] * v0[1]
            if abs(den) < 1e-9:
                continue
            u = (v2[0] * v1[1] - v1[0] * v2[1]) / den
            w = (v0[0] * v2[1] - v2[0] * v0[1]) / den
            if u > 1e-6 and w > 1e-6 and u + w < 1 - 1e-6:
                zs.append(t[:, 2].mean())
        zs = np.sort(zs)
        assert not (len(zs) > 1 and (np.diff(zs) < 0.05).any()), (q, zs)


# -- rails ---------------------------------------------------------------------------------------
def test_rail_bridge_gets_a_viaduct():
    ways = [Way(1, {"railway": "rail"}, np.array([[0.0, -300], [0.0, -80]])),
            Way(2, {"railway": "rail", "bridge": "yes"}, np.array([[0.0, -80], [0.0, 80]])),
            Way(3, {"railway": "rail"}, np.array([[0.0, 80], [0.0, 300]]))]
    mesh, vm = Mesh(), Mesh()
    on_m, via_m, piers = RW._on_bridges(mesh, ways, [], _g, None, deck=None, vmesh=vm)
    assert on_m == 0 and via_m > 150 and piers >= 2
    assert "rl_ballast" in vm.parts and "irl_concrete" in vm.parts and not mesh.parts
    P, N = _parts(vm, "rl_ballast")
    z = P.reshape(-1, 3)[:, 2]
    assert z.min() > 500.0 - 0.5                     # carried at the ends' height over the valley


class _Deck:
    """A drawn road deck 10 m wide at 505 m along x = 0, |y| < 80."""
    def height(self, pts, near=None):
        pts = np.asarray(pts, float)
        on = (np.abs(pts[:, 0]) < 5.0) & (np.abs(pts[:, 1]) < 80.0)
        return np.where(on, 505.0 + 0.001 * pts[:, 1], np.nan)


def _deck_mesh(x0=-5.0, x1=5.0, y0=-80.0, y1=80.0):
    m = Mesh()
    for k in range(int(y1 - y0) // 4):
        ya, yb = y0 + 4 * k, y0 + 4 * (k + 1)
        za, zb = 505.0 + 0.001 * ya, 505.0 + 0.001 * yb
        m.add_quad("pave_asphalt", [(x0, ya, za), (x1, ya, za), (x1, yb, zb), (x0, yb, zb)], (0, 0, 1),
                   [(0, 0), (1, 0), (1, 1), (0, 1)])
    return m


def test_tram_on_a_road_deck_is_embedded():
    """Round C: tram rails are strips draped on the deck surface, never a ballasted viaduct."""
    from irlmap.scene import tram
    ways = [Way(1, {"railway": "tram", "bridge": "yes"}, np.array([[0.0, -70], [0.0, 70]]))]
    rails, slabs, _ = tram.build(ways, [], None, _g, _deck_mesh(), deck=None, log=lambda *a: None)
    assert "rl_tram" in rails.parts and "rl_ballast" not in rails.parts and slabs.is_empty()
    pos = np.asarray(rails.parts["rl_tram"].positions, float)
    want = 505.0 + 0.001 * pos[:, 1] + tram.LIFT
    assert np.abs(pos[:, 2] - want).max() < 0.01
    assert np.ptp(pos[:, 1]) > 130


def test_tram_rails_stop_where_the_deck_ends():
    from irlmap.scene import tram
    ways = [Way(1, {"railway": "tram", "bridge": "yes"}, np.array([[0.0, -70], [0.0, 95]]))]
    rails, _, _ = tram.build(ways, [], None, _g, _deck_mesh(), deck=None, log=lambda *a: None)
    pos = np.asarray(rails.parts["rl_tram"].positions, float)
    assert pos[:, 1].max() < 81.0 and np.abs(pos[:, 2] - 505.0).max() < 0.2


def test_tram_between_two_decks_gets_a_deck_of_its_own():
    """A tram line in the gap between two carriageway decks (Hardbrücke): a drivable deck strip at
    their height, rails embedded in it."""
    from irlmap.scene import tram
    pave = _deck_mesh(-9.0, -2.0)
    pave.extend(_deck_mesh(2.0, 9.0))
    ways = [Way(1, {"railway": "tram", "bridge": "yes"}, np.array([[0.0, -70], [0.0, 70]]))]
    n_before = len(pave.parts["pave_asphalt"].indices)
    rails, slabs, tops = tram.build(ways, [], None, _g, pave, deck=None, log=lambda *a: None)
    assert len(pave.parts["pave_asphalt"].indices) > n_before          # the strip went into the paving
    assert "irl_concrete" in slabs.parts
    pos = np.asarray(rails.parts["rl_tram"].positions, float)
    assert np.ptp(pos[:, 1]) > 120 and np.abs(pos[:, 2] - 505.0).max() < 0.2
    # one deck with the carriageways: closed up to both edges, no parapet between them
    x = np.asarray(tops.parts["pave_asphalt"].positions, float)[:, 0]
    assert x.min() < -2.0 and x.max() > 2.0
    assert np.asarray(slabs.parts["irl_concrete"].positions, float)[:, 2].max() < 505.2


def test_tram_beside_one_deck_has_a_parapet_only_outside():
    from irlmap.scene import tram
    pave = _deck_mesh(3.0, 12.0)            # the road deck 3 m right of the track, nothing on the left
    ways = [Way(1, {"railway": "tram", "bridge": "yes"}, np.array([[0.0, -70], [0.0, 70]]))]
    _, slabs, tops = tram.build(ways, [], None, _g, pave, deck=lambda x, y: 505.0, log=lambda *a: None)
    x = np.asarray(tops.parts["pave_asphalt"].positions, float)[:, 0]
    assert x.max() > 3.0 and abs(x.min() + tram.FREE_HALF) < 0.05
    c = np.asarray(slabs.parts["irl_concrete"].positions, float)
    high = c[c[:, 2] > 505.5]
    assert len(high) and high[:, 0].max() < 0.0


def test_paving_edge_on_a_terrace_keeps_no_saw_teeth():
    from irlmap.scene import paved
    # 1 m squares, x 0..6; the ground drops 5 m beyond x = 5.5 (a terrace edge)
    polys = [[(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)] for x in range(1, 7) for y in range(1, 9)]
    ground = lambda x, y: 500.0 if x < 6.5 else 495.0

    class NoRoads:
        def near(self, *a):
            return []
    pos, _, _, tris = paved._poly_arrays([[np.array(p, float) for p in q] for q in polys], ground, [], NoRoads(), 4.0)
    assert len(tris) == 2 * len(polys) and np.ptp(pos[:, 2]) < 2.5


# -- paint -----------------------------------------------------------------------------------------
def test_plane_through_two_levels_is_too_steep_for_paint():
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert SG._plane_grade(pts, np.array([500.0, 500.02, 500.0, 500.02])) < SG.PAINT_GRADE
    # half the quad on a deck 5 m above the street half a metre away
    pts = np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 1.0], [0.5, 1.0], [1.0, 0.0], [1.0, 1.0]])
    z = np.array([500.0, 500.0, 500.0, 500.0, 505.0, 505.0])
    assert SG._plane_grade(pts, z) > SG.PAINT_GRADE


def test_loose_scraps_of_paving_beside_a_drop_are_removed():
    from irlmap.scene import paved
    # a 10 x 10 m square and two lone triangles beyond it
    xy = np.array([[10.0, 10], [20, 10], [20, 20], [10, 20], [22, 12], [23, 12], [22, 13]])
    tris = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]])
    assert paved._scraps(xy, tris, np.zeros(7, bool)).tolist() == [False, False, True]
    border = np.zeros(7, bool)
    border[4] = True                                     # goes on in the next tile: stays
    assert not paved._scraps(xy, tris, border).any()


def test_tram_deck_has_no_gap_where_the_surface_model_has_none():
    from irlmap.scene import tram
    ways = [Way(1, {"railway": "tram", "bridge": "yes"}, np.array([[0.0, -40], [0.0, 40]]))]
    pave = _deck_mesh(50.0, 60.0)
    deck = lambda x, y: float("nan") if abs(y) < 8 else 510.0
    _, _, tops = tram.build(ways, [], None, _g, pave, deck=deck, log=lambda *a: None)
    p = np.asarray(tops.parts["pave_asphalt"].positions, float)
    assert np.abs(p[:, 2] - 510.0).max() < 0.05 and np.diff(np.unique(p[:, 1])).max() < 1.0
