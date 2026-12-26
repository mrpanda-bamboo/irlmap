"""Small steep patches in a paved square become a slope; real drops stay open for a wall."""
import numpy as np

from irlmap.scene import paved


def _grid(h, n=60):
    x, y = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float), indexing="ij")
    xy = np.column_stack([x.ravel(), y.ravel()])
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    rim = ((xy == 0) | (xy == n - 1)).any(axis=1)
    return xy, np.array([h(*p) for p in xy]), tris, rim


def _run(h):
    xy, z, tris, rim = _grid(h)
    steep = paved._steep(xy, z, tris)
    return xy, z, tris, steep, paved._ease(xy, z, tris, steep, fixed=np.zeros(len(xy), bool), rim=rim)


def test_steep_patch_becomes_a_slope():
    xy, z, tris, steep, (new, left) = _run(lambda x, y: 0.3 * x + 1.5 * np.exp(-((x - 30) ** 2 + (y - 30) ** 2) / 4))
    assert steep.any() and not left.any()
    assert np.abs(new - z)[np.hypot(*(xy - 30).T) > 27].max() < 1e-9        # (16 rings of squares, also across corners)


def test_real_drop_is_left_out():
    xy, z, tris, steep, (new, left) = _run(lambda x, y: 8.0 * (x >= 30) * (24 <= y <= 36))
    assert (left == steep).all() and np.allclose(new, z)


def test_ground_in_a_gap_of_the_paving_stays_low():
    from irlmap.mesh import Mesh
    from irlmap.scene import validate
    m = Mesh()
    part = m.part("pave_asphalt")
    for x0, x1, z in ((0, 10, 1.0), (13, 23, 2.0)):
        i = len(part.positions)
        part.positions += [(x0, 0, z), (x1, 0, z), (x1, 20, z), (x0, 20, z)]
        part.indices += [i, i + 1, i + 2, i, i + 2, i + 3]
    cap = validate.hollow_cap(validate.PaveCap(m, gap=0.0), np.array([[11.5, 10.0], [30.0, 10.0], [5.0, 10.0]]))
    assert abs(cap[0] - 2.0) < 1e-6 and np.isinf(cap[1:]).all()
