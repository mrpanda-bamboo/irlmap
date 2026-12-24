"""Round D: dead ends at walls, roofs mistaken for decks, long crests."""
import numpy as np
from types import SimpleNamespace as NS

from irlmap.scene import roads as R, validate as V


def test_roof_parking_and_its_ramp_are_left_out():
    w = lambda i, pts, **t: NS(id=i, pts=np.array(pts, float), tags={"highway": "service", **t})  # noqa: E731
    street = w(1, [[0, 0], [50, 0]])
    ramp = w(2, [[50, 0], [50, 80]], bridge="yes", layer="2")
    roof = w(3, [[50, 80], [90, 80]], layer="2", service="parking_aisle")
    bridge = w(4, [[0, 0], [0, 40]], bridge="yes", layer="1")
    far = w(5, [[0, 40], [0, 90]])
    out = {x.id for x in R._off_roofs([street, ramp, roof, bridge, far])}
    assert out == {1, 4, 5}
    assert len(R._off_roofs([street, ramp, roof], {2, 3})) == 3


def test_long_tight_crest_is_smoothed_and_fixed_points_stay():
    x = np.arange(140.0) - 40
    z = 400 - 0.5 * 0.03 * np.minimum(np.abs(x - 30), 10) ** 2 - 0.3 * np.maximum(np.abs(x - 30) - 10, 0)
    fixed = np.zeros(140, bool)
    fixed[[0, 1, -2, -1]] = True
    out = V._relax(z, fixed, minor=False)
    assert np.allclose(out[fixed], z[fixed])
    assert not (~fixed[V._kinks(out)]).any()


def test_driveway_falls_no_steeper_than_the_limit():
    z = np.r_[[400.0, 400.0], np.maximum(400 - 0.6 * np.arange(1, 40), 397.5)]
    fixed = np.zeros(len(z), bool)
    fixed[:2] = True
    out = V._relax(z, fixed, minor=True)
    assert np.abs(np.diff(out)).max() < V.MINOR_GRADE + 0.05


def test_tunnels_meeting_underground_share_one_height():
    def road(a, b, z0, z1, tunnel=True):
        n = int(np.hypot(b[0] - a[0], b[1] - a[1])) + 1
        return NS(pts=np.linspace(a, b, n).astype(float), z=np.linspace(z0, z1, n), tunnel=tunnel, rank=1)
    rs = [road((-50, 0), (0, 0), 500, 500, False), road((0, 0), (100, 0), 500, 528), road((100, 0), (200, 0), 503, 502),
          road((200, 0), (250, 0), 502, 502, False), road((100, 0), (100, 80), 507, 501), road((100, 80), (100, 120), 501, 501, False)]
    assert R.tunnel_nodes(rs) == 3
    z = [rs[1].z[-1], rs[2].z[0], rs[4].z[0]]
    assert np.ptp(z) < 1e-6 and 500 < z[0] < 502.5
    assert rs[1].z[0] == 500 and rs[2].z[-1] == 502 and rs[4].z[-1] == 501


def test_paving_outline_is_smooth_and_covers_the_same_area():
    from irlmap.scene import paved as PV
    n = int(PV.TILE / PV.CELL) + 2 * PV.MARGIN
    r, c = np.mgrid[0:n, 0:n]
    mask = (r - PV.MARGIN) * 0.31 + 60 < (c - PV.MARGIN)               # one slanting straight edge
    polys = PV._march(PV._lattice_field(mask), 0.0, 0.0)

    def rough(smooth):
        keep = PV._heights, PV._steep
        PV._heights = lambda xy, *a: np.zeros(len(xy))
        try:
            pos, _, _, tris = PV._poly_arrays(polys, None, None, None, 1.0, smooth=smooth)
        finally:
            PV._heights = keep[0]
        e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
        u, k = np.unique(e, axis=0, return_counts=True)
        rim = pos[np.unique(u[k == 1])][:, :2]
        rim = rim[(rim > 3).all(axis=1) & (rim < PV.TILE - 3).all(axis=1)]
        fit = np.polyfit(rim[:, 1], rim[:, 0], 1)
        a, b, d = (pos[tris[:, i], :2] for i in range(3))
        area = np.abs((b - a)[:, 0] * (d - a)[:, 1] - (b - a)[:, 1] * (d - a)[:, 0]).sum() / 2
        return np.abs(rim[:, 0] - np.polyval(fit, rim[:, 1])).max(), area
    (r0, a0), (r1, a1) = rough(False), rough(True)
    print(r0, r1)
    assert r1 < 0.6 * r0 and abs(a1 - a0) < 0.003 * a0


def test_building_outline_from_ground_triangles():
    from irlmap.sources import buildings3d as B
    L = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 12), (0, 12)]
    tri = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)]
    g = [np.array([(*L[i], 400.0) for i in t]) for t in tri]
    ring = B._outline(g)
    assert abs(abs(B._area(ring)) - 72) < 1e-6 and len(ring) == 6


def test_one_lane_is_not_a_square():
    assert R.lane_cap(NS(lanes=1, oneway=True, priority=8, cycle="")) == 5.5
    assert R.lane_cap(NS(lanes=2, oneway=False, priority=8, cycle="both")) == 11.0
    assert R.lane_cap(NS(lanes=1, oneway=False, priority=4, cycle="")) == 8.0
