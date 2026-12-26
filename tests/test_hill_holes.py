"""The hill over a tunnel stays closed, and nothing under a bridge comes out of its carriageway."""

from types import SimpleNamespace

import numpy as np
import pytest

from irlmap import native
from irlmap.scene import tunnels
from irlmap.sources import buildings3d

needs_native = pytest.mark.skipif(native.lib is None, reason="needs the native library")


def _tile(cut=None):
    """One tile, 1 m grid, a hill 8 m over the road; triangles whose middle lies in `cut` are missing."""
    n = 129
    gx, gy = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    P = np.column_stack([gx.ravel(), gy.ravel(), np.full(n * n, 8.0)]).astype(float)
    a = np.arange(n * n).reshape(n, n)
    q = [a[:-1, :-1].ravel(), a[1:, :-1].ravel(), a[1:, 1:].ravel(), a[:-1, 1:].ravel()]
    I = np.concatenate([np.column_stack(q[:3]), np.column_stack([q[0], q[2], q[3]])])
    if cut:
        c = P[I].mean(axis=1)
        x0, x1, y0, y1 = cut
        I = I[~((c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > y0) & (c[:, 1] < y1))]
    return SimpleNamespace(i=0, j=0, positions=P, indices=I)


@needs_native
def test_the_cap_reaches_past_a_torn_hill():
    c, t, n = np.array([64.0, 40.0]), np.array([0.0, -1.0]), np.array([1.0, 0.0])
    assert tunnels._whole_ground([_tile()], c, t, n, -9.0, 9.0)[0] == tunnels.CAP_BACK
    deep, _ = tunnels._whole_ground([_tile((60, 68, 38, 51.5))], c, t, n, -9.0, 9.0)
    assert 12.5 <= deep <= 15


@needs_native
def test_paving_over_a_tube_is_seen():
    T = np.array([[[0, 0, 5.7], [10, 0, 5.7], [0, 10, 5.7]]], float)
    h = tunnels.paving_over(T)(np.array([[2.0, 2.0], [30.0, 2.0]]), np.zeros(2))
    assert abs(h[0] - 5.7) < 1e-3 and np.isinf(h[1])


def test_house_under_a_bridge_stays_under_it():
    deck = SimpleNamespace(pts=np.array([[0.0, 0.0], [100.0, 0.0]]), z=np.array([7.0, 7.0]), hw=6.0, bridge=True, tunnel=False)
    dem = SimpleNamespace(sample=lambda x, y: np.zeros(len(x)))
    ring = lambda x, y, a, b: np.array([[x, y], [x + a, y], [x + a, y + b], [x, y + b]], float)
    assert abs(buildings3d._under_deck(ring(30, -5, 30, 10), [deck], dem) - 5.5) < 1e-6
    assert buildings3d._under_deck(ring(30, 5, 30, 30), [deck], dem) is None        # (beside it)
    a = SimpleNamespace(tags={"building": "yes"}, outers=[ring(30, -5, 30, 10)])
    buildings3d.bridge_piers([a], [deck], dem)
    assert float(a.tags["irl:max_height"]) == 5.5


@needs_native
def test_a_slit_without_ground_gets_a_bottom():
    from irlmap.mesh import Mesh
    from irlmap.scene import plugs, ramps
    quad = lambda x0, x1, y0, y1, z: np.array([[[x0, y0, z], [x1, y0, z], [x1, y1, z]], [[x0, y0, z], [x1, y1, z], [x0, y1, z]]], float)
    # a road, a slit of 0.3 m, higher ground behind it; the slit ends at more ground on both sides
    T = np.concatenate([quad(-40, 0, -40, 40, 5.0), quad(0.3, 40, -40, 40, 7.0), quad(0, 0.3, -40, -2, 5.0), quad(0, 0.3, 2, 40, 5.0)])
    m = Mesh()
    assert plugs.close(m, T, quad(-6, 0, -6, 6, 5.0), log=lambda *_: None) == 1
    spots, look = plugs.voids(np.concatenate([T, ramps.triangles(m)]), quad(-6, 0, -6, 6, 5.0))
    assert not [s for s in spots if len(s) < 200]
    assert 4.9 < look(np.array([[0.15, 0.0]]))[0] < 5.0
    assert ramps.triangles(m)[..., 2].max() < 7.0
