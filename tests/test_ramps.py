"""Asphalt wedges at lips (scene/ramps.py) and lines that keep off kerbs (export/ailine.Obstacles)."""
import numpy as np
import pytest

from irlmap import native
from irlmap.export import ailine
from irlmap.scene import ramps

pytestmark = pytest.mark.skipif(native.lib is None, reason="needs the native library")


def quad(x0, x1, y0, y1, z):
    a, b, c, d = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
    return [[a, b, c], [a, c, d]]


def top(T, x, y):
    t, i, _ = native.Bvh(T).cast([[x, y, 5.0]], (0, 0, -1), 10.0)
    return 5.0 - t[0] if i[0] >= 0 else np.nan


def profile(T, y=5.0):
    return np.array([top(T, x, y) for x in np.arange(-3, 3, 0.25)])


def test_lip_becomes_a_ramp():
    road = np.array(quad(-5, 0, 0, 10, 0.1) + quad(0, 5, 0, 10, 0.0))
    assert np.abs(np.diff(profile(road))).max() > 0.09
    W = ramps.wedges(road)
    assert len(W) and np.abs(np.diff(profile(np.concatenate([road, W])))).max() < 0.045


def test_gap_showing_lower_ground_is_bridged():
    road = np.array(quad(-5, 0, 0, 10, 0.0) + quad(0.3, 5, 0, 10, 0.02))
    ground = np.array(quad(-5, 5, 0, 10, -0.1))
    W = ramps.wedges(road, [ground])
    assert np.abs(np.diff(profile(np.concatenate([road, ground, W])))).max() < 0.045


def test_open_country_walls_and_flush_joints_get_nothing():
    ground = np.array(quad(-5, 9, 0, 10, -0.1))
    assert not len(ramps.wedges(np.array(quad(-5, 0, 0, 10, 0.0)), [ground]))
    assert not len(ramps.wedges(np.array(quad(-5, 0, 0, 10, 0.0) + quad(0, 5, 0, 10, 0.0)), [ground]))
    wall = np.array([[(0.02, -1, -1.0), (0.02, 11, -1.0), (0.02, 11, 1.0)], [(0.02, -1, -1.0), (0.02, 11, 1.0), (0.02, -1, 1.0)]])
    two = np.array(quad(-5, 0, 0, 10, 0.2) + quad(0, 5, 0, 10, 0.0))
    W = ramps.wedges(two, walls=wall)
    assert not len(W)


def test_line_moves_off_a_kerb_and_a_wall():
    road = [np.array(quad(-10, 100, -4, 4, 0.0))]
    kerb = [np.array(quad(40, 50, -1.0, -0.6, 0.12))]
    xy = np.column_stack([np.arange(0, 90, 1.5), np.zeros(60)])
    sh = ailine.Obstacles(road, kerb, []).shift(xy, np.zeros(60))
    k = np.abs(xy[:, 0] - 45) < 5
    assert (sh[k] > 0.3).all() and abs(sh[0]) < 0.01 and np.abs(np.diff(sh)).max() < 0.12
    wall = [np.array([[(40, 0.8, -1), (50, 0.8, -1), (50, 0.8, 3)], [(40, 0.8, -1), (50, 0.8, 3), (40, 0.8, 3)]], float)]
    sh = ailine.Obstacles(road, [], wall).shift(xy, np.zeros(60))
    assert (sh[k] < -0.15).all()


def test_a_folded_ribbon_has_a_rim_at_the_fold():
    a, b, c, d = (0, 0, 0.1), (0, 4, 0.1), (3, 2, 0.1), (3, 2.5, 0.02)
    P, out, _ = ramps.rims(np.array([[a, b, c], [a, b, d]], float))
    k = np.abs(P[:, :, 0]).max(axis=1) < 1e-9
    assert k.any() and (out[k][:, :, 0] < -0.5).all()
