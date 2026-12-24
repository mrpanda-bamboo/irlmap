"""Coordinates: LV95 <-> WGS84, local frame, region tiles. Scale errors show up here first."""
import math

import numpy as np
import pytest

from irlmap import geo

# Known points (swisstopo): the Bern old observatory is the LV95 origin 2600000/1200000.
BERN = (46.951082773, 7.438632421)


def test_bern_origin():
    e, n = geo.wgs84_to_lv95(*BERN)
    assert abs(float(e) - 2600000) < 1.5 and abs(float(n) - 1200000) < 1.5


@pytest.mark.parametrize("lat,lon", [(47.37, 8.54), (46.0, 6.15), (47.7, 10.4), (46.55, 8.56), (47.04, 9.07)])
def test_round_trip_cm(lat, lon):
    e, n = geo.wgs84_to_lv95(lat, lon)
    la, lo = geo.lv95_to_wgs84(e, n)
    # round trip of the two approximate formulas
    dy = (float(la) - lat) * 111_200
    dx = (float(lo) - lon) * 111_200 * math.cos(math.radians(lat))
    # lv95_to_wgs84 is the coarser of the two swisstopo formulas (~0.4 m mid-CH, up to ~4 m at the
    # western border). Only used for bboxes/preview, never for geometry, so 3 m is acceptable.
    assert math.hypot(dx, dy) < 3.0


def _exact(lat, lon):
    pyproj = pytest.importorskip("pyproj")
    t = pyproj.Transformer.from_crs(4326, 2056, always_xy=True)
    return t.transform(lon, lat)


@pytest.mark.parametrize("lat,lon,name", [
    (47.37, 8.54, "Zuerich"), (46.20, 6.14, "Genf"), (46.81, 9.84, "Davos"),
    (47.04, 9.07, "Glarus"), (46.00, 8.95, "Lugano"), (47.56, 9.65, "Bodensee Ost"),
    (46.55, 8.56, "Furka"), (45.86, 7.00, "Wallis Sued"),
])
def test_against_exact_projection(lat, lon, name, record_property):
    """OSM (WGS84) is converted with swisstopo's *approximate* formulas; aerial photo and DEM are
    native LV95. Any error here is a shift between the road mesh and the photo under it."""
    e, n = geo.wgs84_to_lv95(lat, lon)
    ee, nn = _exact(lat, lon)
    err = math.hypot(float(e) - ee, float(n) - nn)
    record_property("shift_m", round(err, 3))
    print(f"{name}: approx vs exact {err:.2f} m")
    assert err < 2.0, f"{name}: {err:.2f} m"


def test_local_frame_is_metric():
    """1 m north in the local frame must be 1 m on the ground (no scale distortion in the frame)."""
    pyproj = pytest.importorskip("pyproj")
    g = pyproj.Geod(ellps="WGS84")
    f = geo.Frame.around(47.04, 9.07)
    lat, lon = f.to_wgs84(np.array([0.0, 1000.0, 0.0]), np.array([0.0, 0.0, 1000.0]))
    _, _, d_east = g.inv(lon[0], lat[0], lon[1], lat[1])
    _, _, d_north = g.inv(lon[0], lat[0], lon[2], lat[2])
    # LV95 is conformal with a scale factor close to 1 inside CH (< 0.02 % = 20 cm per km)
    assert abs(d_east - 1000) < 0.5 and abs(d_north - 1000) < 0.5


def test_frame_origin_on_tile_grid():
    f = geo.Frame.around(47.04, 9.07)
    assert f.e0 % geo.TILE == 0 and f.n0 % geo.TILE == 0


@pytest.mark.parametrize("size", [1024, 2048, 4096])
def test_square_region_size(size):
    r = geo.square_region(47.04, 9.07, size)
    x0, y0, x1, y1 = r.bounds
    assert abs((x1 - x0) - size) <= geo.TILE and abs((y1 - y0) - size) <= geo.TILE
    cx, cy = r.frame.to_local(47.04, 9.07)
    assert x0 <= cx <= x1 and y0 <= cy <= y1


def test_corridor_covers_route():
    f = geo.Frame(2_700_000, 1_200_000)
    route = np.array([[0, 0], [1000, 0], [1500, 800.0]])
    reg = geo.corridor_region(f, route, 250)
    # every point within 250 m of the route lies on a tile of the region
    rng = np.random.default_rng(1)
    s = rng.random(500)
    pts = route[0] + np.outer(s, route[1] - route[0])
    off = (rng.random(500) - 0.5) * 2 * 250
    pts[:, 1] += off
    assert reg.contains(pts[:, 0], pts[:, 1]).all()


def test_polyline_distance():
    line = np.array([[0, 0], [10, 0.0]])
    d = geo.polyline_distance(np.array([[5, 3], [-4, 3], [10, 0.0]]), line)
    assert np.allclose(d, [3, 5, 0])
