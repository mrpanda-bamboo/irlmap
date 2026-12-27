"""Nothing is see-through; squares are level; an area has no ideal line until start and finish are set."""
import json
import struct

import numpy as np
import pytest

from irlmap import course, native
from irlmap.mesh import Mesh
from irlmap.scene import buildings, overhead, solid, squares

needs_native = pytest.mark.skipif(native.lib is None, reason="native library not built")


def quad(mesh, mat, p, n):
    mesh.add_tri(mat, [p[0], p[1], p[2]], n, [(0, 0)] * 3)
    mesh.add_tri(mat, [p[0], p[2], p[3]], n, [(0, 0)] * 3)


def tris(mesh):
    return np.concatenate([np.asarray(p.positions, float)[np.asarray(p.indices, int).reshape(-1, 3)] for p in mesh.parts.values()])


def test_one_sided_wall_gets_its_back_once():
    m = Mesh()
    wall = [(0, 0, 0), (4, 0, 0), (4, 0, 3), (0, 0, 3)]
    quad(m, "irl_concrete", wall, (0, -1, 0))
    b = solid.backs(m)
    T, B = tris(m), tris(b)
    nt, nb = (np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]) for X in (T, B))
    assert len(B) == len(T) and (nt * nb.mean(axis=0)).sum(axis=1).max() < 0
    both = Mesh()
    both.extend(m)
    both.extend(b)
    assert not solid.backs(both).parts            # already there from both sides


@needs_native
def test_free_paving_edge_reaches_the_ground():
    m = Mesh()
    quad(m, "pave_asphalt", [(0, 0, 1), (10, 0, 1), (10, 10, 1), (0, 10, 1)], (0, 0, 1))
    ground = np.array([[(-20, -20, 0.5), (30, -20, 0.5), (30, 30, 0.5)], [(-20, -20, 0.5), (30, 30, 0.5), (-20, 30, 0.5)]], float)
    s = solid.skirts(m, [ground], log=lambda *_: None)
    P = np.asarray(s.parts["pave_asphalt"].positions)          # (0.6 m: still a kerb of asphalt, higher is concrete)
    assert P[:, 2].max() == pytest.approx(1.0) and P[:, 2].min() < 0.5
    flush = ground + [0, 0, 0.49]
    assert not solid.skirts(m, [flush], log=lambda *_: None).parts


def test_open_roof_is_a_closed_slab():
    m = Mesh()
    roof = np.array([(0, 0, 4), (6, 0, 4), (6, 3, 4), (0, 3, 4)], float)
    buildings._fascia(m, [roof])
    P = tris(m).reshape(-1, 3)
    assert P[:, 2].min() == pytest.approx(4 - buildings.SLAB) and P[:, 2].max() == pytest.approx(4)


@needs_native
def test_no_lamp_under_or_in_a_deck():
    deck = np.array([[(-5, -50, 8), (5, -50, 8), (5, 50, 8)], [(-5, -50, 8), (5, 50, 8), (-5, 50, 8)]], float)
    sp = overhead.Space([deck], [], [(20.0, y, 0.0) for y in range(-10, 10)])
    assert not sp.free((0, 0), 0.0, 9.0)
    assert sp.free((0, 0), 0.0, 4.0)                 # a low sign fits under it
    assert sp.free((12, 0), 0.0, 9.0)
    assert not sp.free((21, 0), 0.0, 9.0)            # beside a rail
    assert sp.ceiling([(0, 0), (30, 0)], [0, 0])[0] == pytest.approx(8)
    d, z = sp.edge((0, 0), (1, 0), 8.0)
    assert 4.5 <= d <= 5.0 and z == pytest.approx(8, abs=0.01)


def test_square_found_and_level():
    def ring(c, r, n=24):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])

    class AV:
        mid = ring((0, 0), 18)
        small = [ring((38 * np.cos(t), 38 * np.sin(t)), 5) for t in np.arange(10) * 2 * np.pi / 10]
        polys = {"Gartenanlage": [(mid, [])] + [(s, []) for s in small],
                 "uebrige_befestigte": [(np.array([(-90, -90), (90, -90), (90, 90), (-90, 90)], float), [mid] + small)]}

    class Dem:
        def sample(self, x, y):
            x, y = np.asarray(x, float), np.asarray(y, float)
            return 400 + 0.01 * x - 2.0 * (np.hypot(x, y) < 25)

    s = squares.find(AV())
    assert len(s) == 1 and len(s[0].patches) == 10
    d = squares.Levelled(Dem(), s)
    x = np.linspace(-35, 35, 30)
    assert np.allclose(d.sample(x, np.zeros(30)), 400 + 0.01 * x, atol=0.02)
    assert d.sample(np.array([80.0]), np.array([0.0]))[0] == pytest.approx(400.8)
    AV.polys["uebrige_befestigte"] = []
    assert not squares.find(AV())


def _track(tmp_path, loop):
    n = 400
    a = np.arange(n) * 2 * np.pi / n
    P = np.column_stack([200 * np.cos(a), np.full(n, 5.0), 200 * np.sin(a)])
    (tmp_path / "ai").mkdir()
    (tmp_path / "data").mkdir()
    b = struct.pack("<4i", 7, n, 0, 0) + b"".join(struct.pack("<4fi", *p, i * 3.14, i) for i, p in enumerate(P))
    e = np.zeros((n, 18), "<f4")
    e[:, 4], e[:, 5], e[:, 6] = 200.0, 3.0, 4.0
    (tmp_path / "ai" / "fast_lane.ai").write_bytes(b + struct.pack("<i", n) + e.tobytes() + struct.pack("<i", 0))
    road = {"frame": [2660000, 1250000], "step": 3.14, "pts": P.tolist()}
    if loop:
        road["loop"] = True
    (tmp_path / "data" / "irlmap_road.json").write_text(json.dumps(road))
    return road


def _line(tmp_path):
    b = (tmp_path / "data" / "ideal_line.ai").read_bytes()
    n = struct.unpack_from("<4i", b)[1]
    assert len(b) == 16 + n * 92 + 8
    P = np.frombuffer(b, "<f4", n * 5, 16).reshape(n, 5)
    s = np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1)
    assert s.max() < 8 and np.allclose(np.cumsum(s), P[1:, 3] - P[0, 3], atol=0.05 * P[-1, 3])
    assert np.linalg.norm(P[-1, :3] - P[0, :3]) < 150
    return P


def _seen(P):
    """The part of the line above the ground; the way back from the finish to the start lies below it."""
    k = int(np.argmax(P[:, 1] < P[0, 1] - 1)) or len(P)
    assert (P[k:, 1] < P[0, 1]).all() and P[k:, 1].min() < -400
    return P[:k]


def test_area_has_no_ideal_line_until_start_and_finish(tmp_path):
    road = _track(tmp_path, True)
    course.reset_course(tmp_path)
    assert _line(tmp_path)[:, 1].max() < -100                       # far below the ground
    at = lambda i: course.to_wgs84(road, road["pts"][i])            # noqa: E731
    c = course.set_course(tmp_path, at(350), at(100))               # on through the first point of the lap
    L = _seen(_line(tmp_path))
    assert len(L) == 151 and c["length"] == pytest.approx(L[-1, 3], rel=0.03)
    assert np.allclose(L[0, :3], road["pts"][350], atol=0.2) and np.allclose(L[-1, :3], road["pts"][100], atol=0.2)


def test_road_track_line_whole_cut_and_turned(tmp_path):
    road = _track(tmp_path, False)
    course.reset_course(tmp_path)
    assert len(_line(tmp_path)) == 400                              # the whole route, closed here
    at = lambda i: course.to_wgs84(road, road["pts"][i])            # noqa: E731
    course.set_course(tmp_path, at(300), at(100))
    L = _seen(_line(tmp_path))
    assert len(L) == 201 and np.allclose(L[0, :3], road["pts"][300], atol=0.2)


def test_way_between_two_streets_of_an_area(tmp_path):
    from irlmap import network
    _track(tmp_path, True)

    def street(a, b, hw=3.0, one=0, pr=5):
        n = max(2, int(np.hypot(*(np.array(b) - a)) / 6) + 1)
        P = np.column_stack([np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n), np.full(n, 5.0)])
        return {"p": P.tolist(), "hw": hw, "one": one, "pr": pr}
    A, B, C = street((0, 0), (300, 0)), street((300, 0), (300, 300)), street((300, 300), (0, 0), one=1)
    na, nb, nc = len(A["p"]) - 1, len(B["p"]) - 1, len(C["p"]) - 1
    net = {"version": 1, "roads": [A, B, C], "links": [[0, na, 1, 0], [1, nb, 2, 0], [2, nc, 0, 0]]}
    (tmp_path / "data" / "irlmap_net.json").write_text(json.dumps(net))
    fr = course.Frame(2660000, 1250000)
    ll = lambda x, y: tuple(float(v) for v in fr.to_wgs84(x, y))    # noqa: E731
    c = course.set_course(tmp_path, ll(20, 1), ll(299, 290))
    assert c["length"] == pytest.approx(570, abs=25) and c["start_dir"][0] > 0.9      # not against the one-way street
    L = _seen(_line(tmp_path))
    assert np.hypot(L[-1, 0] - 300, L[-1, 2] + 290) < 5 and L[:, 1].min() > 4.8
    back = course.set_course(tmp_path, ll(299, 290), ll(20, 1), save=False)
    assert back["length"] < 450                                      # the diagonal one-way street
    assert network.load(tmp_path) is not None
    r = course.read_course(tmp_path)
    assert r["free"] and r["set"] and len(r["route_ll"]) > 20
    via = course.set_course(tmp_path, ll(20, 1), ll(299, 290), save=False, via=[ll(150, 1)])
    assert abs(via["length"] - c["length"]) < 3 and len(via["via_ll"]) == 1      # a point on the way changes nothing
    course.reset_course(tmp_path)
    assert not course.read_course(tmp_path)["set"] and _line(tmp_path)[:, 1].max() < -100


def test_ground_under_a_house_is_a_plain_floor():
    from PIL import Image
    from irlmap.scene import paved, squares
    img = Image.fromarray(np.full((256, 256, 3), (40, 160, 40), np.uint8))
    ortho = {(0, 0): img}
    T = paved.TILE
    assert squares.floors(ortho, [np.array([(T / 4, T / 4), (T / 2, T / 4), (T / 2, T / 2), (T / 4, T / 2)])], log=lambda *a: None) == 1
    a = np.asarray(ortho[(0, 0)]).astype(int)
    assert abs(a[160, 96, 0] - a[160, 96, 1]) < 2 and tuple(a[60, 200]) == (40, 160, 40)
