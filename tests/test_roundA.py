"""Round A: no solid wall in a carriageway (offline)."""
import numpy as np

from irlmap.mesh import Mesh
from irlmap.scene import barriers as B
from irlmap.scene import roads as R
from irlmap.scene import validate as V


def _road(pts, z=400.0, width=6.0, bridge=False, kind="residential", prio=4):
    pts = np.asarray(pts, float)
    r = R.Road(0, kind, pts, width, 2, False, bridge, "asphalt", prio, False)
    r.z = np.full(len(pts), z) if np.isscalar(z) else np.asarray(z, float)
    r.keep = np.ones(len(pts), bool)
    return r


def _straight(x0=0.0, x1=60.0, y=0.0, **kw):
    n = int(x1 - x0) + 1
    return _road(np.column_stack([np.linspace(x0, x1, n), np.full(n, y)]), **kw)


def _wall(mesh, mat, a, b, z0, z1):
    mesh.add_quad(mat, [(*a, z0), (*b, z0), (*b, z1), (*a, z1)], (0, 1, 0), [(0, 0), (1, 0), (1, 1), (0, 1)])


def test_wall_across_a_road_is_found_and_cut_with_a_gap():
    road = _straight()
    m = Mesh()
    _wall(m, "bw_wall", (30.0, -20.0), (30.0, 20.0), 399.7, 401.5)      # 40 m across the 6 m road
    rep = V.Report()
    V.walls_in_roads([(m, (0.0, 0.0), "roadside")], [road], rep, log=lambda *a: None)
    assert rep.walls_found == 2 and rep.walls_left == 0 and rep.ok
    P = np.asarray(m.parts["bw_wall"].positions)
    tri = P[np.asarray(m.parts["bw_wall"].indices).reshape(-1, 3)]
    ys = tri[:, :, 1].mean(axis=1)
    assert (ys < -3.0).any() and (ys > 3.0).any()                   # both ends of the wall stay
    on_road = np.abs(tri[:, :, 1]).max(axis=1) < 2.5
    in_band = tri[:, :, 2].max(axis=1) > 400.0 + V.WALL_LOW + 0.01
    assert not (on_road & in_band).any()                               # nothing above the road surface left


def test_wall_under_a_bridge_and_house_above_a_tunnel_are_fine():
    deck = _straight(z=410.0, bridge=True)
    m = Mesh()
    _wall(m, "bw_wall", (30.0, -10.0), (30.0, 10.0), 399.7, 401.5)      # on the ground, 8.5 m under the deck
    assert V.count_walls([(m, (0, 0), "roadside")], [deck]) == 0
    tunnel = _straight(z=380.0, bridge=True)
    tunnel.tunnel = True
    h = Mesh()
    _wall(h, "irl_wall", (20.0, -2.0), (40.0, -2.0), 399.0, 408.0)
    assert V.count_walls([(h, (0, 0), "buildings")], [tunnel]) == 0
    # the same wall on a road at its foot stands in the carriageway
    assert V.count_walls([(h, (0, 0), "buildings")], [_straight(z=399.0)]) == 2


def test_wall_beside_the_road_and_facade_details_do_not_count():
    road = _straight()
    m = Mesh()
    _wall(m, "irl_wall", (0.0, 3.3), (60.0, 3.3), 399.0, 410.0)        # 0.3 m beyond the 3 m edge
    _wall(m, "irl_d_shutter", (10.0, 1.0), (12.0, 1.0), 400.5, 402.0)   # details: not collision
    assert V.count_walls([(m, (0, 0), "buildings")], [road]) == 0


def test_offset_of_building_chunks_is_applied():
    road = _straight(x0=1000.0, x1=1060.0)
    m = Mesh()
    _wall(m, "irl_wall", (30.0, -10.0), (30.0, 10.0), 399.0, 405.0)     # chunk-local coordinates
    assert V.count_walls([(m, (1000.0, 0.0), "buildings")], [road]) == 2
    assert V.count_walls([(m, (0.0, 0.0), "buildings")], [road]) == 0


def test_no_round_cap_beyond_the_ribbon_end():
    road = _straight(x0=0.0, x1=30.0)
    cw = V.Carriageways([road])
    hit = cw.hits(np.array([[31.5, 0.0], [29.0, 0.0], [10.0, 2.9]]), np.array([400.5] * 3))
    assert list(hit) == [False, True, False]


def test_map_edge_blocks_are_not_part_of_the_check():
    # (barriers.edge_closures are irl_concrete across the road on purpose: the pipeline keeps them in their
    # own mesh, added to the roadside only after walls_in_roads)
    assert "irl_concrete" in V.WALL_ROADSIDE
    assert B.EDGE_BLOCK[0] > V.WALL_LOW


class _Area:
    def __init__(self, ring, tags=None, b3d=None):
        self.tags = tags or {"building": "yes"}
        self.outers = [np.asarray(ring, float)]
        self.b3d = b3d
        self.orig = None if b3d is None else np.asarray(ring, float)


class _B3D:
    """A box house as swissBUILDINGS3D walls."""
    def __init__(self, x0, y0, x1, y1, z0=400.0, z1=410.0):
        c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        self.walls = [np.array([(*c[k], z0), (*c[(k + 1) % 4], z0), (*c[(k + 1) % 4], z1), (*c[k], z1)])
                      for k in range(4)]
        self.roofs = [np.array([(*p, z1) for p in c])]
        self.grounds = [np.array([(*p, z0) for p in c])]
        self.base = z0


def test_service_way_is_narrowed_between_surveyed_houses():
    r = _straight(width=5.0, kind="service", prio=2)
    house = _Area([(20, 2.0), (40, 2.0), (40, 12), (20, 12)], b3d=_B3D(20, 2.0, 40, 12))
    assert R.fit_surveyed([r], [house]) == 1
    assert R.SURVEYED_CLEAR + r.hw <= 2.0 + 1e-6 or abs(r.pts[30, 1]) > 0.1     # narrowed or shifted off
    assert r.width >= 2.6


def test_narrowing_stops_at_the_minimum_then_the_way_is_shifted():
    r = _straight(width=3.5, kind="service", prio=2)
    house = _Area([(20, 0.9), (40, 0.9), (40, 12), (20, 12)], b3d=_B3D(20, 0.9, 40, 12))
    R.fit_surveyed([r], [house])
    assert r.width >= 2.6 - 1e-9
    assert r.pts[30, 1] < -0.3                      # moved away from the house (to the right)
    assert abs(r.pts[0, 1]) < 1e-9 and abs(r.pts[-1, 1]) < 1e-9     # ends stay at their junctions


def test_driveway_ending_in_a_house_stops_before_its_wall():
    r = _straight(x1=40.0, kind="service", prio=2)
    house = _Area([(34, -6), (50, -6), (50, 6), (34, 6)], b3d=_B3D(34, -6, 50, 6))
    R.fit_surveyed([r], [house])
    assert r.pts[-1, 0] < 34.0


def test_flare_is_cut_back_at_a_house():
    r = _straight()
    r.flare = np.zeros(len(r.pts))
    r.flare[:5] = 3.0
    house = _Area([(0, 4.0), (6, 4.0), (6, 10), (0, 10)])
    R.clip_flares([r], [house])
    assert r.flare[:5].max() <= 4.0 - r.hw - R.SURVEYED_CLEAR + 1e-6


def test_paving_wall_run_keeps_off_a_bridge_deck():
    from irlmap.scene import paved as Pv
    deck = _straight(z=402.0, bridge=True)
    cw = V.Carriageways([deck], inset=0.0)
    seg = np.array([[30.0, -20.0, 401.8], [30.0, 20.0, 401.8]])
    runs = Pv._off_roads(seg, np.array([403.0, 403.0]), cw, up=True)
    assert len(runs) == 2 and all(np.abs(s[:, 1]).min() >= 3.0 - 0.01 for s, _ in runs)
    low = Pv._off_roads(seg - [0, 0, 10.0], np.array([393.0, 393.0]), cw, up=True)
    assert len(low) == 1                                 # a wall 10 m under the deck stays whole


def test_osm_wall_is_split_where_it_crosses_a_deck():
    deck = _straight(z=401.0, bridge=True)
    cw = V.Carriageways([deck], inset=-B.CLEAR)
    p = np.column_stack([np.full(21, 30.0), np.linspace(-20, 20, 21)])
    runs = B._off_decks(p, np.full(21, 400.8), cw, 1.2)
    assert len(runs) == 2
    assert len(B._off_decks(p, np.full(21, 380.0), cw, 1.2)) == 1


def _tapered(**kw):
    r = _straight(**kw)
    r.flare = np.zeros(len(r.pts))
    r.flare[40:] = np.linspace(0.0, 1.5, len(r.pts) - 40)       # width step eased (roads._taper)
    return r


def test_bridge_structures_follow_the_ribbon_width():
    deck = _tapered(z=410.0, bridge=True)
    m = R.bridge_structures([deck], lambda x, y: 400.0, None)
    assert V.count_walls([(m, (0, 0), "bridges")], [deck]) == 0


def test_tunnel_tube_follows_the_ribbon_width_and_stays_under_a_street_above():
    from irlmap.scene import tunnels as Tn
    tube = _tapered(z=400.0, bridge=True)
    tube.tunnel = True
    m = Tn.structures([tube], lambda x, y: 420.0, log=lambda *a: None)
    assert V.count_walls([(m, (0, 0), "bridges")], [tube]) == 0
    street = _road(np.column_stack([np.full(41, 30.0), np.linspace(-20, 20, 41)]), z=405.0, width=7.0)
    m = Tn.structures([tube, street], lambda x, y: 420.0, log=lambda *a: None)
    assert V.count_walls([(m, (0, 0), "bridges")], [tube, street]) == 0     # the vault stays under the street


def test_deck_width_table_works_with_a_level_cut():
    """(a deck beside another level has Road.cut: the Zuerich build of 2026-12-22 stopped there)"""
    deck = _straight(z=410.0, bridge=True)
    deck.cut = np.full((len(deck.pts), 2), np.nan)
    deck.cut[:, 0], deck.cut[:, 1] = -2.0, np.inf
    cw = V.Carriageways([deck], which=[0], inset={0: -1.5})
    assert np.allclose(cw.hr, 3.5) and np.allclose(cw.hl, 4.5)      # (each side ends where it is cut)
