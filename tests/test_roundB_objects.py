"""Round B, part 2: objects seen in the in-game photos (offline).

Basel Bankverein (windows floating over an arcade), Bern Bundesterrasse (our drop wall in and out of the
surveyed terrace wall, terrain trench with spikes), Zürich underpass portal (terrain through the approach
road), Bern Kleine Westtangente (house wall in the tunnel tube), Basel old town (house a little in a lane)."""
import numpy as np

from irlmap.geo import TILE
from irlmap.mesh import Mesh
from irlmap.scene import buildings as Bd
from irlmap.scene import paved as Pv
from irlmap.scene import roads as R
from irlmap.scene import tunnels as Tn
from irlmap.scene import validate as V
from irlmap.scene.terrain import TerrainTile
from irlmap.sources.buildings3d import Building3D


def _road(pts, z=400.0, width=6.0, bridge=False, kind="residential", prio=4):
    pts = np.asarray(pts, float)
    r = R.Road(0, kind, pts, width, 2, False, bridge, "asphalt", prio, False)
    r.z = np.full(len(pts), z) if np.isscalar(z) else np.asarray(z, float)
    r.keep = np.ones(len(pts), bool)
    return r


def _straight(x0=0.0, x1=60.0, y=0.0, **kw):
    n = int(x1 - x0) + 1
    return _road(np.column_stack([np.linspace(x0, x1, n), np.full(n, y)]), **kw)


def _quad_tris(a, b, z0, z1):
    """A vertical wall a -> b from z0 to z1 as two triangles (the survey delivers triangles)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return [np.array([[*a, z0], [*b, z0], [*b, z1]]), np.array([[*a, z0], [*b, z1], [*a, z1]])]


def _tile(i, j, zf, res=1.0):
    n = int(round(TILE / res)) + 1
    c = np.arange(n) * res
    gx, gy = np.meshgrid(i * TILE + c, j * TILE + c)
    P = np.column_stack([gx.ravel(), gy.ravel(), zf(gx.ravel(), gy.ravel())])
    return TerrainTile(i, j, res, P, np.zeros_like(P), np.zeros((len(P), 2)), np.zeros((0, 3), int))


# -- 1. facade openings only on wall that reaches up from the ground ---------------------------------
def test_coverage_stops_at_a_gap_between_wall_pieces():
    bot, top = Bd._covered_from_ground([[(0.0, 1.0), (8.0, 10.0)], [(0.0, 4.0), (4.1, 10.0)], []])
    assert top[0] == 1.0                 # plinth step + parapet, nothing between: an arcade
    assert top[1] == 10.0                # two triangles of one wall meet: continuous
    assert not np.isfinite(bot[2])


def test_no_windows_over_an_arcade():
    full = _quad_tris((0, 0), (12, 0), 100.0, 110.0)
    arcade = _quad_tris((0, 0), (12, 0), 100.0, 101.0) + _quad_tris((0, 0), (12, 0), 108.0, 110.0)
    assert len(Bd._wall_lines(full)) == 1
    assert Bd._wall_lines(arcade) == []
    m = Mesh()
    Bd._details_3d(m, Bd._wall_lines(arcade), 100.0, None, True, "office", 300.0, np.zeros(2), None)
    assert "irl_d_window" not in m.parts


# -- 2. paving edge walls ------------------------------------------------------------------------------
def test_wall_line_helpers():
    P = np.array([[0, 0, 0], [0.5, 0.0, 0], [1.0, 0.1, 0], [3.0, 0.0, 0], [3.4, 0.0, 0], [6.0, 0.0, 0]], float)
    Q = Pv._drop_short(P, 1.2)
    assert len(Q) < len(P) and (Q[0] == P[0]).all() and (Q[-1] == P[-1]).all()
    assert (np.hypot(*np.diff(Q[:, :2], axis=0).T) >= 1.2 - 1e-9).all()
    saw = np.array([5.0, 6.0, 5.0, 6.0, 5.0, 6.0, 5.0])
    s = Pv._smooth_top(saw)
    assert s.min() >= 5.0 and np.ptp(s[1:-1]) < 0.5         # capped along the run, no saw-tooth


class _Area:
    def __init__(self, ring, b3d=None):
        self.outers = [np.asarray(ring, float)]
        self.tags = {"building": "yes"}
        if b3d is not None:
            self.b3d, self.orig = b3d, self.outers[0].copy()


def test_solid_lines_from_surveyed_walls_and_osm_outlines():
    wall = Building3D("Mauer gross", "", walls=_quad_tris((0, 0), (20, 0), 530.0, 540.0)
                      + _quad_tris((0, 0.5), (20, 0.5), 539.9, 540.0))      # (a coping strip: too low a wall)
    house = _Area([(40, 40), (50, 40), (50, 50), (40, 50)])
    sol = Pv.solid_lines([_Area([(0, -1), (20, -1), (20, 1), (0, 1)], wall), house])
    near = sol.near(np.array([[10.0, 1.0], [10.0, 3.0], [45.0, 39.0], [45.0, 45.0]]), Pv.SOLID_NEAR)
    assert near.tolist() == [True, False, True, False]


def test_edge_wall_run_leaves_out_a_surveyed_wall():
    seg = np.array([[0.0, 1.0, 540.0], [40.0, 1.0, 540.0]])
    sol = Pv.SolidLines([(np.array([0.0, 0.0]), np.array([20.0, 0.0]))])
    runs = Pv._off_roads(seg, np.array([530.0, 530.0]), None, up=False, solids=sol)
    assert len(runs) == 1
    s, _ = runs[0]
    assert s[:, 0].min() >= 20.0 + Pv.SOLID_NEAR - 1.0           # only the part beyond the surveyed wall
    assert len(Pv._off_roads(seg, np.array([530.0, 530.0]), None, up=False)) == 1


def test_drop_wall_terrain_is_a_ramp_not_a_trench():
    # paving edge along y = 64 (paving to the south), hillside falling north at 1.2 m per m
    zf = lambda x, y: np.where(y <= 64.0, 540.0, 540.0 - 3.0 - 1.2 * (y - 64.0))     # noqa: E731
    tile = _tile(0, 0, zf)
    _, ground = V._tile_sampler([tile])
    a, b, n = np.array([30.0, 64.0]), np.array([50.0, 64.0]), np.array([0.0, 1.0])
    foot = min(ground(40.0, 64.0 + r) for r in Pv.DROP_REACH)
    Pv._lower_beside({(0, 0): tile}, a, b, n, foot, ground)
    P = tile.positions
    col = P[(P[:, 0] == 40.0) & (P[:, 1] >= 62.0) & (P[:, 1] <= 70.0)]
    col = col[np.argsort(col[:, 1])]
    dz = np.diff(col[:, 2])
    assert (dz <= 1e-6).all()                                    # falls away steadily from the wall
    assert np.abs(dz).max() < 3.0 + 1e-6                         # no cliff at the rim of a dug-out trench
    assert col[col[:, 1] == 65.0, 2][0] > foot + 1.0            # not dug down to the foot of the slope


# -- 3./4. tunnels ---------------------------------------------------------------------------------------
def test_house_wall_is_cut_out_of_a_tunnel_tube_but_upper_floors_stay():
    tube = _straight(z=549.0, bridge=True)
    tube.tunnel = True
    m = Mesh()
    m.add_quad("irl_wall_ind", [(30.0, -20.0, 536.0), (30.0, 20.0, 536.0), (30.0, 20.0, 570.0), (30.0, -20.0, 570.0)],
               (1, 0, 0), [(0, 0), (1, 0), (1, 1), (0, 1)])
    chunks = {(0, 0): (m, (0.0, 0.0))}
    assert Tn.clear_buildings(chunks, [tube], log=lambda *a: None) > 0
    P = np.asarray(m.parts["irl_wall_ind"].positions)
    T = P[np.asarray(m.parts["irl_wall_ind"].indices).reshape(-1, 3)]
    lat = np.abs(T[:, :, 1]).max(axis=1)
    zlo, zhi = T[:, :, 2].min(axis=1), T[:, :, 2].max(axis=1)
    inside = lat < tube.hw + Tn.WALK
    assert not (inside & (zhi > 549.0 + Tn.TUBE_LOW + 0.01) & (zlo < 549.0 + Tn.TUBE_HEAD - 0.01)).any()
    assert (zlo > 549.0 + Tn.CROWN).any()                        # the house above the passage is kept
    assert (lat > tube.hw + Tn.WALK + 1.0).any()                 # and its wall beside the tube


def test_terrain_in_front_of_a_portal_goes_under_a_minor_approach_road():
    tube = _road(np.column_stack([np.linspace(40, 60, 21), np.full(21, 64.0)]), z=400.0, bridge=True)
    tube.tunnel = True
    approach = _road(np.column_stack([np.linspace(10, 40, 31), np.full(31, 64.0)]), z=400.0, kind="service", prio=2)
    tile = _tile(0, 0, lambda x, y: np.full(len(x), 400.1))      # 10 cm through the road
    opened = Tn._open_ends([tube, approach], [0])
    n = Tn._clear_aprons([tile], [tube, approach], [0], opened)
    assert n > 0
    P = tile.positions
    on = (P[:, 0] > 26.0) & (P[:, 0] < 39.5) & (np.abs(P[:, 1] - 64.0) < 2.5)
    assert (P[on, 2] <= 400.0 - Tn.APRON_GAP + 1e-6).all()
    far = (P[:, 0] < 15.0) & (np.abs(P[:, 1] - 64.0) < 2.5)
    assert (P[far, 2] > 400.05).all()                            # only the portal's apron


# -- 5. surveyed house a little in a lane -----------------------------------------------------------------
class _Index:
    def __init__(self, roads):
        self.roads = roads

    def near(self, *box):
        return [(ri, si) for ri, r in enumerate(self.roads) for si in range(len(r.pts) - 1)]


def test_house_reaching_into_a_lane_is_nudged_out_of_it():
    lane = _straight(z=400.0, width=4.0)                         # hw 2.0
    house = Building3D("", "", walls=_quad_tris((20, 1.0), (30, 1.0), 399.0, 410.0)
                       + _quad_tris((30, 1.0), (30, 10.0), 399.0, 410.0),
                       roofs=[np.array([[20, 1.0, 410.0], [30, 1.0, 410.0], [30, 10.0, 410.0]])])
    out = Bd._nudged(house, [lane], _Index([lane]), np.zeros(2))
    ys = np.concatenate([w[:, 1] for w in out.walls + out.roofs])
    assert ys.min() >= lane.hw + Bd.NUDGE_CLEAR - 1e-6
    assert V.count_walls([(_mesh_of(out), (0, 0), "buildings")], [lane]) == 0
    wide = _straight(z=400.0, width=9.0)                         # hw 4.5
    deep = Building3D("", "", walls=_quad_tris((20, 1.5), (30, 1.5), 399.0, 410.0))
    assert Bd._nudged(deep, [wide], _Index([wide]), np.zeros(2)) is deep       # 3 m in: left to the cut
    tunnel = _straight(z=400.0, width=4.0, bridge=True)
    tunnel.tunnel = True
    assert Bd._nudged(house, [tunnel], _Index([tunnel]), np.zeros(2)) is house  # a passage stays a passage


def _mesh_of(b3):
    m = Mesh()
    Bd._from_3d(m, b3, np.zeros(3), 400.0, "irl_wall_0", "irl_roof_tile_0", "")
    return m
