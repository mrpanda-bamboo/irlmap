"""Thin towers without a building number are no houses (swissBUILDINGS3D along the Hardbruecke)."""
import numpy as np

from irlmap.sources import buildings3d as B


def box(w, d, h, kind="Gebaeude Einzelhaus", egid=""):
    roof = np.array([[0, 0, h], [w, 0, h], [w, d, h], [0, d, h]], float)
    c = roof[:, :2]
    walls = [np.array([[*c[i], 0], [*c[i - 1], 0], [*c[i - 1], h], [*c[i], h]], float) for i in range(4)]
    return B.Building3D(kind, egid, [roof], walls, [])


def test_pillars():
    assert B.is_pillar(box(3.2, 3.0, 14.6))
    assert not B.is_pillar(box(3.2, 3.0, 14.6, egid="123"))          # a registered building
    assert not B.is_pillar(box(2.2, 2.2, 40.0, kind="Hochkamin"))    # a chimney is a chimney
    assert not B.is_pillar(box(3.0, 3.0, 3.0))                       # a shed
    assert not B.is_pillar(box(10.0, 12.0, 60.0))                    # a high-rise
