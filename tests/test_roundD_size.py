"""Round D: smaller tracks (window frames, terrain under paving)."""
from types import SimpleNamespace as NS

import numpy as np

from irlmap.mesh import Mesh
from irlmap.scene import buildings as B
from irlmap.scene import validate as V


def test_window_frame_is_light_and_faces_outwards():
    m = Mesh()
    a, t, n = np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, -1.0])
    B._window(m, a, t, n, 5.0, 3.0, 0, None)
    p = m.parts["irl_d_stone"]
    assert p.vertex_count <= 32
    P, N = np.array(p.positions), np.array(p.normals)
    for i, j, k in p.indices:
        g = np.cross(P[j] - P[i], P[k] - P[i])
        assert np.linalg.norm(g) > 0 and g @ (N[i] + N[j] + N[k]) > 0
    assert P[:, 1].max() <= 1e-9 and P[:, 1].min() >= -0.111          # on the wall, outwards only
    w, h, _ = B.WIN[0]
    assert P[:, 0].min() >= 5 - w / 2 - 0.071 and P[:, 2].max() <= 3 + h + 0.101


def test_ground_under_paving_is_left_out_but_not_at_its_rim():
    x, y = np.meshgrid(np.arange(41.0), np.arange(41.0))
    pos = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    q = np.array([[i, i + 1, i + 42, i + 41] for r in range(40) for i in range(r * 41, r * 41 + 40)])
    tile = NS(positions=pos, indices=np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]))
    pave = Mesh()
    pave.add_quad("pave_asphalt", [(10, 10, .04), (30, 10, .04), (30, 30, .04), (10, 30, .04)], (0, 0, 1), [(0, 0)] * 4)
    gone, total = V.hide_covered([tile], pave)
    assert total == 3200 and 550 < gone < 800
    c = pos[tile.shown].mean(axis=1)[:, :2]
    inside = ((c > 12) & (c < 28)).all(axis=1)
    assert not inside.any()                                 # the middle is gone
    rim = ((c > 10) & (c < 30)).all(axis=1)
    assert rim.sum() == 800 - gone                          # the rim stays
    high = Mesh()
    high.add_quad("pave_asphalt", [(10, 10, 6), (30, 10, 6), (30, 30, 6), (10, 30, 6)], (0, 0, 1), [(0, 0)] * 4)
    assert V.hide_covered([tile], high)[0] == 0              # a deck above hides nothing


def test_no_teeth_beside_dropped_paving():
    from irlmap.scene import paved
    q = [(r * 11 + c, r * 11 + c + 1, r * 11 + c + 12, r * 11 + c + 11) for r in range(10) for c in range(10)]
    tris = np.array([t for a, b, c, d in q for t in ((a, b, c), (a, c, d))])
    row, col = (tris.min(axis=1) // 11), (tris.min(axis=1) % 11)
    keep = ~((row >= 4) & (row <= 6) & ~((row == 5) & (col == 5)))       # a dropped band with one quad left in it
    k2 = paved._teeth(tris, keep)
    assert not k2[(row == 5) & (col == 5)].any()
    assert k2[row <= 2].all() and k2[row >= 8].all()
    assert not (k2 & ~keep).any()


def test_buffer_stripes_stay_in_their_cell():
    from irlmap.scene import railinfra as RI
    a = np.asarray(RI.wagon_texture(), int)
    H, W = a.shape[:2]
    for cell in ("open", "orange", "grey"):
        u0, v0, u1, v1 = RI.CELL[cell]
        c = a[int(v0 * H) + 12:int(v1 * H) - 12, int(u0 * W) + 2:int(u1 * W) - 2]
        assert (c.min(axis=2) > 200).mean() == 0 and c.std(axis=(0, 1)).max() < 25


def test_solid_meshes_are_written_in_small_blocks():
    from irlmap.export import assetto as A
    x, y = np.meshgrid(np.arange(301.0), np.arange(301.0))
    pos = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    i = (np.arange(300)[:, None] * 301 + np.arange(300)).ravel()
    idx = np.concatenate([np.column_stack([i, i + 1, i + 302]), np.column_stack([i, i + 302, i + 301])])
    parts = [p.reshape(-1, 3) for p in A._solid_chunks(pos, idx.reshape(-1))]
    assert max(len(p) for p in parts) <= A.SOLID_TRIS
    assert all(np.ptp(pos[p][:, :, :2].reshape(-1, 2), axis=0).max() <= A.SOLID_BLOCK + 2 for p in parts)
    assert sorted(map(tuple, np.concatenate(parts))) == sorted(map(tuple, idx))      # nothing lost or doubled


def test_tank_wagon_is_closed_at_both_ends():
    from irlmap.scene import railinfra as RI
    m = Mesh()
    RI._wagon(m, np.array([3.0, 4.0]), 0.0, np.array([0.6, 0.8]), "tank", 16.0, np.random.default_rng(1))
    p = m.parts["rw_body"]
    P, N = np.array(p.positions), np.array(p.normals)
    I = np.array([t for t in p.indices])
    g = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    assert (np.einsum("ij,ij->i", g, N[I].mean(axis=1)) > 0).all()          # every face looks outwards


def test_no_parapet_stub_between_two_blocked_edges():
    from irlmap.scene.bridges import _no_stubs
    b = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0], bool)
    assert _no_stubs(b, short=3).tolist() == [True] * 4 + [False] * 5 + [True] + [False] * 2


def test_parapet_ends_at_the_footway_of_the_next_deck():
    from types import SimpleNamespace as N
    from irlmap.scene.bridges import _on_footway
    pts = np.column_stack([np.arange(0.0, 51.0), np.zeros(51)])
    deck = N(pts=pts, hw=4.0, flare=None, z=np.full(51, 10.0), walks={1.0: 2.0})
    q = np.array([[25.0, 5.0], [25.0, -5.0], [25.0, 3.0], [25.0, 6.5], [0.1, 5.0], [25.0, 5.0]])
    z = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 2.0])
    assert _on_footway([None, deck], [0, 1], 0, q, z).tolist() == [True, False, False, False, False, False]


def test_surveyed_footway_is_paved_right_up_to_the_road():
    from irlmap.scene import paved
    from irlmap.scene import roads as R
    pts = np.column_stack([np.arange(5.0, 125.0), np.full(120, 60.0)])
    r = R.Road(1, "secondary", pts, 7.0, 2, False, False, "asphalt", 7, True)
    r.z = np.full(120, 400.0)
    r.keep = np.ones(120, bool)
    street = [np.array([[5, 56.5], [124, 56.5], [124, 63.5], [5, 63.5]]), []]
    walk = [np.array([[5, 63.5], [124, 63.5], [124, 69.0], [5, 69.0]]), []]
    size = paved.N + 2 * paved.MARGIN
    grey = np.full((size, size, 3), 0.3, np.float32)
    shared = ([r], R.SegmentIndex([r]), [], [], [], [], [street], [], [], [], [walk], [], [])
    m = paved._tile_mask(shared, (0, 0, grey, True))
    win = paved._Window(0, 0)
    for y in np.arange(63.0, 68.6, 0.5):                      # from under the road edge to the outer side
        px = win.px([[60.0, y]])[0].astype(int)
        assert m[px[1], px[0]], y


def test_footways_of_two_streets_join_round_the_corner():
    from irlmap.scene import roads as R
    from irlmap.scene import roadside as RS

    def end(ri, inner, d, out):
        i, d, out = (np.asarray(v, float) for v in (inner, d, out))
        return dict(ri=ri, d=d, out=out, inner=i, top=i + 0.15 * out, outer=i + 1.8 * out, ze=0.0, zi=0.12, zo=0.15, g=0.1)
    pts = np.column_stack([np.arange(500.0, 520.0), np.zeros(20)])      # (far away: nothing covers the corner)
    r = R.Road(1, "residential", pts, 6.0, 2, False, False, "asphalt", 4, False)
    r.z, r.keep = np.zeros(20), np.ones(20, bool)
    index = R.SegmentIndex([r])
    a = end(0, (0, 0), (1, 0), (0, -1))                        # street running east, its footway to the south
    c = end(1, (2, -1.0), np.array([-1, 1]) / 2 ** .5, np.array([-1, -1]) / 2 ** .5)   # the side street's corner
    lone = end(2, (50, 0), (1, 0), (0, -1))
    m = Mesh()
    assert RS._join_ends(m, [r], index, [a, c, lone]) == 1
    walk = np.array(m.parts["sw_walk"].positions)
    assert {(0.0, -0.15), (0.0, -1.8)} <= {tuple(np.round(p[:2], 2)) for p in walk}
    curb = m.parts["sw_curb"]
    P = np.array(curb.positions)
    assert 4 <= (P[:, 0] > 45).sum() <= 12                       # only the lone end has a ramp
    far = end(1, (6, -1.0), np.array([-1, 1]) / 2 ** .5, np.array([-1, -1]) / 2 ** .5)
    assert RS._join_ends(Mesh(), [r], index, [a, far]) == 0


def test_road_stays_low_under_a_railway_bridge_left_in_the_terrain():
    from irlmap.scene import roads as R
    P = np.column_stack([np.arange(120.0), np.zeros(120)])
    d = 380.0 - 0.01 * np.arange(120)
    d[50:84] = 385.0
    rail = [np.array([[60.0, -30], [60, 30]]), np.array([[70.0, -30], [70, 30]])]
    z, n = R.level_under_bridges(P, d, rail)
    assert n == 1 and abs(z - (380.0 - 0.01 * np.arange(120))).max() < 0.05
    assert R.level_under_bridges(P, d, [np.array([[10.0, -30], [10, 30]])])[1] == 0      # crosses elsewhere
    hill = 380.0 + 5 * np.exp(-((np.arange(120) - 65) / 20.0) ** 2)                      # a real hill, no faces
    assert R.level_under_bridges(P, hill, rail)[1] == 0
    bank = np.where(np.arange(120) > 50, 385.0, 380.0)                                   # a step up only
    assert R.level_under_bridges(P, bank, rail)[1] == 0


def test_stop_line_lies_before_the_crossing():
    from irlmap.scene import signage as S
    c, d = np.zeros(2), np.array([1.0, 0.0])
    z = lambda x: [(np.array([x, 0.0]), d, 4.0)]
    assert S._stop_back(c, d, []) == 0.5
    assert S._stop_back(c, d, z(0.0)) == 3.0                # 1 m before the bars (which start 2 m back)
    assert S._stop_back(c, d, z(-4.0)) == 7.0 and S._stop_back(c, d, z(3.0)) == 0.5
    assert S._stop_back(c, -d, z(0.0)) == 3.0 and S._stop_back(c, d, z(-20.0)) == 0.5
