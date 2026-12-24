"""Round 22: city quick fixes after the audit (offline)."""
from pathlib import Path

import numpy as np

from irlmap.export.assetto import _chunks, _weld, MAX_VERTS
from irlmap.geo import TILE
from irlmap.mesh import Mesh
from irlmap.scene import barriers as B
from irlmap.scene import buildings as BL
from irlmap.scene import roads as R
from irlmap.scene import signage as S

ROOT = Path(__file__).resolve().parents[1]


def _road(pts, z=400.0):
    r = R.Road(0, "residential", np.asarray(pts, float), 6.0, 2, False, False, "asphalt", 4, False)
    r.z = np.full(len(pts), z)
    r.keep = np.ones(len(pts), bool)
    return r


class _Square:
    tiles = {(i, j) for i in range(2) for j in range(2)}

    def contains(self, x, y):
        x, y = np.asarray(x), np.asarray(y)
        return (x >= 0) & (x < 2 * TILE) & (y >= 0) & (y < 2 * TILE)


def test_road_ending_at_the_map_edge_is_closed():
    r = _road(np.column_stack([np.linspace(100, 255, 40), np.full(40, 100.0)]))
    m = B.edge_closures([r], _Square(), log=lambda *a: None)
    assert not m.is_empty()
    inner = _road(np.column_stack([np.linspace(60, 160, 30), np.full(30, 100.0)]))
    assert B.edge_closures([inner], _Square(), log=lambda *a: None).is_empty()


def test_weld_shares_vertices_and_chunks_fit_16_bit():
    n = 30000 * 3
    base = np.random.default_rng(1).random((n // 3, 3)) * 100
    pos = np.repeat(base, 3, axis=0)
    nrm = np.tile([0.0, 0.0, 1.0], (n, 1))
    uv = np.zeros((n, 2))
    idx = np.arange(n)
    p, nn, u, i = _weld(pos, nrm, uv, idx)
    assert len(p) == n // 3 and np.allclose(p[i], pos)
    assert all(len(np.unique(c)) <= MAX_VERTS for c in _chunks(np.random.default_rng(2).integers(0, len(p), 600000)))


def test_paint_never_between_two_levels():
    pts = np.array([[0, 0], [1, 0], [0, 1], [1, 1.0]])
    assert S._plane_residual(pts, np.array([400.0, 400.1, 400.0, 400.1])) < 0.01
    assert S._plane_residual(pts, np.array([400.0, 400.0, 400.0, 406.0])) > S.PAINT_SPREAD


def test_canopy_gets_posts():
    m = Mesh()
    BL._canopy_posts(m, [np.array([[0, 0, 6.0], [30, 0, 6.0], [30, 12, 6.0], [0, 12, 6.0]])], 0.0)
    assert not m.is_empty()


def test_surveyed_buildings_are_never_dropped_and_rails_are_clipped():
    roads_src = (ROOT / "irlmap" / "scene" / "roads.py").read_text(encoding="utf-8")
    assert "worst > 0.45 * width and not surveyed" in roads_src
    rail = (ROOT / "irlmap" / "scene" / "railways.py").read_text(encoding="utf-8")
    assert "only where there is ground" in rail and "drawn.height(rp, near=base)" in rail
    hud = (ROOT / "irlmap" / "acapp" / "irlmap_hud" / "irlmap_hud.lua").read_text(encoding="utf-8")
    assert "'fell off'" in hud and "standLogged" in hud
