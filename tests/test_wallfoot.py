"""Ground and paving at the foot of walls (scene/wallfoot.py), far window panes, aprons on decks."""
from types import SimpleNamespace

import numpy as np

from irlmap.mesh import Mesh
from irlmap.scene import wallfoot


def _tile(height, n=17):
    x, y = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    P = np.column_stack([x.ravel(), y.ravel(), height(x, y).ravel()]).astype(np.float32)
    g = np.arange(n * n).reshape(n, n)
    a, b, c, d = g[:-1, :-1].ravel(), g[:-1, 1:].ravel(), g[1:, 1:].ravel(), g[1:, :-1].ravel()
    I = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    return SimpleNamespace(i=0, j=0, positions=P, normals=np.tile(np.float32([0, 0, 1]), (len(P), 1)),
                           uvs=P[:, :2].copy(), indices=I)


def _at(tl, x, y):
    """Highest ground at (x, y)."""
    T = np.asarray(tl.positions, float)[np.asarray(tl.indices).reshape(-1, 3)]
    best = -np.inf
    for a, b, c in T:
        m = np.column_stack([b[:2] - a[:2], c[:2] - a[:2]])
        if abs(np.linalg.det(m)) < 1e-9:
            continue
        u, v = np.linalg.solve(m, np.array([x, y]) - a[:2])
        if u >= -1e-6 and v >= -1e-6 and u + v <= 1 + 1e-6:
            best = max(best, a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]))
    return best


def test_no_ground_in_front_of_the_wall():
    tl = _tile(lambda x, y: np.where(x > 8.2, 5.0, 0.0))
    face = [(np.array([8.4, 1.0]), np.array([8.4, 15.0]), np.array([-1.0, 0.0]), 0.0, 0.0)]
    assert _at(tl, 8.35, 7.3) > 1.0                 # the slanted triangle stuck out of the wall
    assert wallfoot.cut([tl], face, log=lambda *_: None) > 10
    for y in np.linspace(1.5, 14.5, 14):
        assert _at(tl, 8.35, y) < 0.05
        assert _at(tl, 9.5, y) > 4.9                # the bank behind stays


def test_paving_does_not_climb_to_the_wall():
    m = Mesh()
    p = m.part("pave_asphalt")
    for x in np.arange(0, 9.0):
        for y in np.arange(0, 11.0):
            p.positions.append((float(x), float(y), 0.2 * max(0.0, x - 5.0)))
    seg = np.array([[8.0, 0.0, 0.6], [8.0, 10.0, 0.6]])        # paving on its left
    new = wallfoot.level(m, seg)
    z = np.array([q[2] for q in p.positions])
    assert z.max() < 0.25 and new[:, 2].max() < 0.25


def test_far_panes_stand_clear_of_the_wall():
    from irlmap.export import assetto
    m = Mesh()
    m.add_quad("irl_d_window", [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], (0, -1, 0), [(0, 0), (1, 0), (1, 1), (0, 1)])
    m.add_quad("irl_d_stone", [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], (0, -1, 0), [(0, 0), (1, 0), (1, 1), (0, 1)])
    far = assetto._far_panes(m, 0.5)
    assert list(far.parts) == ["irl_d_window"]
    assert np.allclose(np.asarray(far.parts["irl_d_window"].positions)[:, 1], -0.5)
    assert sum(len(q.parts["irl_d_window"].indices) for q in assetto._cells(m, 128.0).values()) == 2


def test_the_yard_above_stays_up():
    """Two walls 1 m apart: the street below is levelled, the yard behind them keeps its height."""
    m = Mesh()
    p = m.part("pave_asphalt")

    def patch(x0, x1, z):
        b = len(p.positions)
        xs = np.arange(x0, x1 + 0.1)
        for x in xs:
            for y in range(11):
                p.positions.append((float(x), float(y), z(x)))
        for i in range(len(xs) - 1):
            for j in range(10):
                a = b + i * 11 + j
                p.indices += [(a, a + 11, a + 12), (a, a + 12, a + 1)]
    patch(0, 8, lambda x: 0.2 * max(0.0, x - 5.0))
    n = len(p.positions)
    patch(9, 15, lambda x: 3.0)
    own = {(160, 20 * y) for y in range(11)}
    wallfoot.level(m, np.array([[8.0, 0.0, 0.6], [8.0, 10.0, 0.6]]), edge=own)
    z = np.array([q[2] for q in p.positions])
    assert z[:n].max() < 0.25 and (z[n:] == 3.0).all()


def test_hill_over_a_tunnel_mouth_keeps_its_ground():
    face = [(np.array([8.4, 1.0]), np.array([8.4, 15.0]), np.array([-1.0, 0.0]), 0.0, 0.0)]
    tl = _tile(lambda x, y: 6.0 + 0 * x)
    wallfoot.cut([tl], face, log=lambda *_: None, held=lambda xy: xy[:, 1] > 7.5)
    assert min(_at(tl, x, y) for x in (7.3, 8.3, 8.6) for y in (9.0, 12.0)) > 5.9      # (the hill above the mouth)
    assert _at(tl, 8.2, 4.0) < 0.6                                                     # (the rest is cut as before)


def test_deep_drops_get_a_parapet():
    from irlmap.scene import paved
    h = paved.parapet([0.8, 1.0, 5.0, 1.0, 5.0, 1.0, 0.9])
    assert h[0] == 0.15 and h[-1] == 0.15
    assert (h[1:6] > 0.8).all()                     # (no gap between two deep places)


def test_a_bank_higher_than_its_wall_starts_at_the_wall_top():
    tl = _tile(lambda x, y: np.where(x > 8.2, 5.0, 0.0))
    face = [(np.array([8.4, 1.0]), np.array([8.4, 15.0]), np.array([-1.0, 0.0]), 0.0, 0.0, 1.5, 1.5)]
    wallfoot.cut([tl], face, log=lambda *_: None)
    for y in np.linspace(1.5, 14.5, 14):
        assert _at(tl, 8.35, y) < 0.05
        assert _at(tl, 8.47, y) < 2.6               # no gap between the top of the wall and the ground
        assert _at(tl, 9.5, y) > 4.9
