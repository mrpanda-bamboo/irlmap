"""Procedural textures (tileable where it matters), so maps need no third-party art."""

from __future__ import annotations

import numpy as np
from PIL import Image


def tile_noise(size, cells: int, seed: int, aspect: float = 1.0) -> np.ndarray:
    """Tileable value noise in [0, 1]; size is an int or (h, w).

    aspect = world height / world width of the texture, so features stay round."""
    h, w = (size, size) if np.isscalar(size) else size
    rng = np.random.default_rng(seed)
    cy = max(1, int(round(cells * aspect)))
    g = rng.random((cy, cells))

    def axis(n, cells):
        u = np.arange(n) * cells / n
        i0 = np.floor(u).astype(int)
        f = u - i0
        return i0, (i0 + 1) % cells, f * f * (3 - 2 * f)

    r0, r1, fr = axis(h, cy)
    c0, c1, fc = axis(w, cells)
    top = g[r0][:, c0] * (1 - fc) + g[r0][:, c1] * fc
    bot = g[r1][:, c0] * (1 - fc) + g[r1][:, c1] * fc
    return top * (1 - fr)[:, None] + bot * fr[:, None]


def fbm(size, base_cells: int, octaves: int, seed: int, gain: float = 0.5, aspect: float = 1.0) -> np.ndarray:
    h, w = (size, size) if np.isscalar(size) else size
    out = np.zeros((h, w))
    amp, total, cells = 1.0, 0.0, base_cells
    for o in range(octaves):
        if cells > max(h, w):
            break
        out += amp * tile_noise((h, w), cells, seed + o * 101, aspect)
        total += amp
        amp *= gain
        cells *= 2
    return out / total


def rgb(a) -> Image.Image:
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")


def rgba(a) -> Image.Image:
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")


def normal_from_height(hmap: np.ndarray, strength: float) -> Image.Image:
    gx = (np.roll(hmap, -1, axis=1) - np.roll(hmap, 1, axis=1)) * strength
    gy = (np.roll(hmap, -1, axis=0) - np.roll(hmap, 1, axis=0)) * strength
    n = np.stack([-gx, gy, np.ones_like(gx)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return rgb(n * 0.5 + 0.5)


# -- Roads: U across the carriageway, V along it (one tile = 12 m) ------------
ROAD_TILE_M = 12.0
LINE_TILE_M = 36.0     # marked roads: one tile holds whole Swiss dash periods (3/6, 6/12, 4/2 all divide 36)
# Swiss centre line patterns (SSV 6.03 Leitlinie, 6.05 Vorwarnlinie, 6.01 Sicherheitslinie): (dash, gap) m
CENTRE = {"d3": (3.0, 6.0),     # Leitlinie in built-up areas
          "d6": (6.0, 12.0),    # Leitlinie outside (longer dashes, as on Swiss rural main roads)
          "vw": (4.0, 2.0),     # Vorwarnlinie before a Sicherheitslinie
          "sl": None,           # Sicherheitslinie: solid, no overtaking
          "no": ()}             # no centre line
YELLOW = np.array([0.78, 0.64, 0.10])   # Swiss yellow (Velostreifen, bus stops)
CYCLE_W = 1.5          # Velostreifen width from the edge (m)


def tile_m(material: str) -> float:
    """Texture repeat length (m along the road) of a road material."""
    return LINE_TILE_M if material.startswith(("road_2way", "road_ow")) else ROAD_TILE_M


def _road_wear(h, w, width_m, tile, rng, style, centre):
    """Repairs, sealed cracks and manhole covers on an asphalt tile, in metres across (x) and along
    (y). Returns masks (patch tone -1..1, seam, crack, manhole metal, manhole ring), all (h, w).
    Shapes crossing the tile end are drawn on both ends (the texture repeats along the road)."""
    from PIL import ImageDraw
    sx, sy = w / width_m, h / tile                 # pixels per metre across / along

    def canvas():
        img = Image.new("L", (w, h), 0)
        return img, ImageDraw.Draw(img)

    def poly(d, pts, fill=None, outline=None, width=1):
        for dy in (-tile, 0.0, tile):
            q = [(x * sx, (y + dy) * sy) for x, y in pts]
            if fill is not None:
                d.polygon(q, fill=fill)
            if outline is not None:
                d.line(q + [q[0]], fill=outline, width=width)

    tone_img, tone = canvas()
    seam_img, seam = canvas()
    # repairs: patches over a lane, and trenches (pipes laid under the road) across or along it
    for _ in range(rng.poisson(tile / 18.0)):
        if rng.random() < 0.3:     # trench across the road
            y0, ln = rng.uniform(0, tile), rng.uniform(0.5, 0.9)
            pts = [(0.2, y0), (width_m - 0.2, y0 + rng.uniform(-0.3, 0.3)), (width_m - 0.2, y0 + ln), (0.2, y0 + ln)]
        else:
            wx, ln = rng.uniform(0.8, min(3.2, width_m * 0.6)), rng.uniform(1.0, 7.0)
            x0, y0 = rng.uniform(0.1, max(0.2, width_m - wx - 0.1)), rng.uniform(0, tile)
            pts = [(x0, y0), (x0 + wx, y0), (x0 + wx, y0 + ln), (x0, y0 + ln)]
        poly(tone, pts, fill=int(rng.choice([60, 200])))      # darker (new) or lighter (old) asphalt
        poly(seam, pts, outline=255, width=max(1, int(0.05 * sx)))
    crack_img, crack = canvas()
    n_cracks = rng.poisson(tile / (5.0 if centre != "d3" else 8.0))
    for _ in range(n_cracks):
        # mostly along the road (in the wheel tracks, beside the centre and edge), some across
        x = rng.choice([0.25, 0.5, 0.75, 0.08, 0.92]) * width_m + rng.normal(0, 0.25)
        y = rng.uniform(0, tile)
        ang = rng.normal(np.pi / 2, 0.25) if rng.random() < 0.8 else rng.normal(0, 0.3)
        pts = [(x, y)]
        for _ in range(rng.integers(4, 14)):
            ang += rng.normal(0, 0.35)
            step = rng.uniform(0.15, 0.45)
            x, y = x + np.cos(ang) * step, y + np.sin(ang) * step
            pts.append((float(np.clip(x, 0.05, width_m - 0.05)), y))
        for dy in (-tile, 0.0, tile):
            crack.line([(px * sx, (py + dy) * sy) for px, py in pts], fill=255, width=max(1, int(0.03 * sx)))
    metal_img, metal = canvas()
    ring_img, ring = canvas()
    if style in ("2way", "oneway", "plain", "area") and (centre == "d3" or style in ("plain", "area")):
        for _ in range(rng.poisson(tile / 30.0)):
            # covers sit in a lane, clear of the painted lines and the wheel tracks
            cx = rng.choice([0.5 / 2, 1.5 / 2]) * width_m if style == "2way" else rng.uniform(0.25, 0.75) * width_m
            cx += rng.normal(0, 0.15)
            cy, r = rng.uniform(0, tile), rng.choice([0.31, 0.31, 0.25])
            for dy in (-tile, 0.0, tile):
                box = [(cx - r) * sx, (cy + dy - r) * sy, (cx + r) * sx, (cy + dy + r) * sy]
                metal.ellipse(box, fill=255)
                ring.ellipse(box, outline=255, width=max(1, int(0.05 * sx)))
    f = lambda img: np.asarray(img, np.float32) / 255
    return (f(tone_img) * 2 - 1) * (f(tone_img) > 0), f(seam_img), f(crack_img), f(metal_img), f(ring_img)


def road_textures(width_m: float, style: str, lanes: int = 2, seed: int = 1, w: int = 512, h: int = 2048,
                  centre: str = "d6", edges: bool = True, cycle: str = "", tile: float | None = None):
    """style: 'plain' | '2way' | 'oneway' | 'ring' | 'gravel' | 'area'. Returns (diffuse, normal, maps, paint mask).
    Marked styles: centre = key of CENTRE, edges = solid edge lines, cycle = 'left'/'right'/'both' yellow
    dashed Velostreifen line CYCLE_W inside the edge; tile = metres per texture repeat."""
    tile = tile or (LINE_TILE_M if style in ("2way", "oneway") else ROAD_TILE_M)
    rng = np.random.default_rng(seed)
    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h
    asp = tile / width_m
    grain = fbm((h, w), 48, 4, seed, aspect=asp)             # aggregate
    speck = rng.random((h, w))
    patches = fbm((h, w), 2, 3, seed + 7, aspect=asp)        # repairs, wear
    if style == "gravel":
        base = 0.42 + 0.16 * (grain - 0.5) + 0.10 * (patches - 0.5)
        col = np.dstack([base * 1.05, base * 0.98, base * 0.86])
        col += (speck > 0.985)[..., None] * 0.15
        ruts = np.exp(-((u - 0.28) / 0.07) ** 2) + np.exp(-((u - 0.72) / 0.07) ** 2)
        col *= (1 - 0.10 * ruts)[None, :, None]
        hgt = grain + 0.5 * speck
        maps = np.dstack([np.full((h, w), 0.05), np.full((h, w), 0.15), np.zeros((h, w))])
        return rgb(col), normal_from_height(hgt, 2.5), rgb(maps), np.zeros((h, w))

    base = 0.185 + 0.035 * (grain - 0.5) + 0.018 * (patches - 0.5)
    base += (speck > 0.992) * 0.10 - (speck < 0.006) * 0.05
    # Polished wheel tracks: two per lane.
    n_lanes = max(1, lanes if style == "oneway" else 2)
    tracks = np.zeros(w)
    for k in range(n_lanes):
        c = (k + 0.5) / n_lanes
        half = 0.5 / n_lanes
        for off in (-0.42, 0.42):
            tracks += np.exp(-((u - (c + off * half)) / (0.08 * half)) ** 2)
    if style in ("area", "ring"):    # squares and roundabouts: no wheel tracks (rings would show)
        tracks[:] = 0.0
    base = base[...] * (1 - 0.10 * tracks[None, :])
    # wear of a real road: repairs (darker new or lighter old asphalt with sealed seams), sealed
    # cracks (black bitumen lines) and, in towns, manhole covers
    tone, seam, crack, metal, ring = _road_wear(h, w, width_m, tile, rng, style, centre)
    base = base * (1 + 0.22 * tone) * (1 - 0.22 * seam) * (1 - 0.45 * crack)
    holes = fbm((h, w), 64, 2, seed + 11)
    cover = 0.17 + 0.05 * (holes > 0.55) - 0.03 * (holes < 0.3)        # cast iron, a grip pattern
    base = base * (1 - metal) + cover * metal
    base = base * (1 - 0.4 * ring)
    col = np.dstack([base, base, base * 1.03])
    paint = np.zeros((h, w))
    yellow = np.zeros((h, w))
    m_per_u = width_m
    line_w = 0.15 / m_per_u
    along = v * tile

    def dashed(pattern):
        if pattern is None:
            return np.ones(h, bool)
        if pattern == ():
            return np.zeros(h, bool)
        a, b = pattern
        return (along % (a + b)) < a

    if style in ("2way", "oneway"):
        edge = 0.30 / m_per_u
        if edges:
            for c in (edge, 1 - edge):
                paint[:, np.abs(u - c) < line_w / 2] = 1
        if style == "oneway":
            lane_dash = dashed(CENTRE[centre if centre in ("d3", "no") else "d6"])
            for c in [k / n_lanes for k in range(1, n_lanes)]:
                paint[np.ix_(lane_dash, np.abs(u - c) < line_w / 2)] = 1
        else:
            paint[np.ix_(dashed(CENTRE.get(centre, CENTRE["d6"])), np.abs(u - 0.5) < line_w / 2)] = 1
            if lanes >= 4:     # multi-lane two-way road: lane lines in each half
                per = lanes // 2
                lane_dash = dashed(CENTRE[centre if centre in ("d3", "no") else "d6"])
                for k in range(1, per):
                    for c in (0.5 * k / per, 1 - 0.5 * k / per):
                        paint[np.ix_(lane_dash, np.abs(u - c) < line_w / 2)] = 1
        if cycle:
            cyc = dashed((1.0, 1.0))
            sides = {"left": [CYCLE_W / m_per_u], "right": [1 - CYCLE_W / m_per_u],
                     "both": [CYCLE_W / m_per_u, 1 - CYCLE_W / m_per_u]}[cycle]
            for c in sides:
                yellow[np.ix_(cyc, np.abs(u - c) < 0.12 / m_per_u)] = 1
    wear = np.clip(0.75 + 0.35 * fbm((h, w), 24, 3, seed + 3, aspect=asp) - 0.25 * (speck < 0.03), 0, 1)
    paint *= wear
    yellow *= wear
    col = col * (1 - paint[..., None]) + 0.86 * paint[..., None]
    col = col * (1 - yellow[..., None]) + YELLOW[None, None, :] * yellow[..., None]
    paint = np.maximum(paint, yellow)
    hgt = grain * 0.6 + 0.4 * speck - 0.8 * crack - 0.5 * ring + 0.3 * metal * (holes > 0.55)
    spec = 0.18 + 0.25 * paint + 0.10 * tracks[None, :] + 0.15 * crack + 0.2 * metal
    maps = np.dstack([spec, 0.25 + 0.2 * tracks[None, :] + 0 * paint, np.zeros((h, w))])
    return rgb(col), normal_from_height(hgt, 1.6), rgb(maps), paint


# -- Buildings -------------------------------------------------------------------
# Windows, doors, shutters and balconies are geometry (see scene/buildings.py); the walls only carry
# plaster. Albedos are kept realistic (plaster ~0.6-0.75): brighter walls burn out in the sun.
# Facade variant: (plaster colour, shutter colour index into SHUTTERS or None, window variant).
FACADES = [
    ((0.80, 0.78, 0.73), 0, 0),      # off-white, green shutters, classic window
    ((0.83, 0.82, 0.79), 1, 1),      # white, brown shutters, window with transom
    ((0.78, 0.72, 0.60), 2, 0),      # cream, grey shutters
    ((0.72, 0.72, 0.70), None, 2),   # light grey, modern
    ((0.80, 0.72, 0.58), 3, 1),      # light ochre, dark red shutters
    ((0.78, 0.66, 0.60), 4, 0),      # salmon, off-white shutters
    ((0.70, 0.72, 0.66), None, 2),   # pale green-grey, modern
    ((0.82, 0.80, 0.75), 3, 0),      # white, dark red shutters
]
WALL_COLORS = [f[0] for f in FACADES]
SHUTTERS = [(0.22, 0.33, 0.24), (0.38, 0.26, 0.16), (0.48, 0.48, 0.46), (0.40, 0.14, 0.12),
            (0.80, 0.79, 0.76)]
# Weathered clay (brown-red, not orange), dark brown and grey fibre-cement slates.
ROOFS = [(0.38, 0.23, 0.18), (0.31, 0.21, 0.17), (0.24, 0.24, 0.25), (0.42, 0.27, 0.21), (0.33, 0.32, 0.31)]
WINDOW_VARIANTS = 4   # atlas columns: classic, transom, modern, balcony door
DOOR_VARIANTS = 3     # atlas columns: wooden door, glass door, garage / industrial gate


def plaster_texture(color, size=512, seed=0) -> Image.Image:
    """4 m x 4 m of rough plaster with faint weathering towards the bottom (v = 0 at the base)."""
    n = fbm(size, 24, 5, seed)
    blotch = fbm(size, 5, 3, seed + 7)
    v = 1 - (np.arange(size) + 0.5) / size
    streak = fbm((size, size), 64, 2, seed + 3, aspect=0.08)
    grime = np.clip(1.0 - v * 1.6, 0, 1)[:, None] * (0.6 + 0.4 * streak)
    c = np.array(color)[None, None, :] * (0.94 + 0.08 * n[..., None] + 0.05 * (blotch[..., None] - 0.5))
    c *= (1 - 0.10 * grime)[..., None]
    return rgb(c)


def _glass(uu, vv, n, x0, x1, y0, y1):
    """Glass with a sky reflection that fades to a dim interior, and a hint of curtains."""
    t = np.clip((vv - y0) / max(y1 - y0, 1e-6), 0, 1)
    sky = np.array([0.42, 0.50, 0.58])[None, None, :] * (0.45 + 0.55 * t[..., None] ** 1.5)
    inside = np.array([0.10, 0.10, 0.11])[None, None, :]
    mix = 0.55 + 0.25 * n[..., None]
    g = sky * mix + inside * (1 - mix)
    curtain = (np.abs((uu - x0) / max(x1 - x0, 1e-6) - 0.5) > 0.34) & (t > 0.25)
    g[curtain] = g[curtain] * 0.55 + np.array([0.62, 0.60, 0.56]) * 0.45
    return g


def window_atlas(cell=256, seed=11) -> Image.Image:
    """Four window variants side by side, each cell = one whole window (frame included)."""
    h, w = 2 * cell, WINDOW_VARIANTS * cell
    n = fbm((h, w), 8, 3, seed)
    u = (np.arange(w) + 0.5) / cell
    v = 1 - (np.arange(h) + 0.5) / h
    uu, vv = np.meshgrid(u, v)
    col = np.floor(uu).astype(int)
    fu = uu - col                       # 0..1 inside a cell
    c = np.zeros((h, w, 3))
    white, grey = np.array([0.86, 0.86, 0.84]), np.array([0.26, 0.27, 0.29])
    for k in range(WINDOW_VARIANTS):
        m = col == k
        frame = grey if k == 2 else white
        c[m] = frame
        fw, fh = (0.035, 0.022) if k == 2 else (0.07, 0.045)
        inner = m & (fu > fw) & (fu < 1 - fw) & (vv > fh) & (vv < 1 - fh)
        gl = _glass(fu, vv, n, fw, 1 - fw, fh, 1 - fh)
        c[inner] = gl[inner]
        if k in (0, 1, 3):              # two casements: centre post
            post = inner & (np.abs(fu - 0.5) < 0.035)
            c[post] = frame
        if k == 0:                      # glazing bars: three panes per casement
            for y in (0.37, 0.68):
                c[inner & (np.abs(vv - y) < 0.012)] = frame
        if k == 1:                      # transom
            c[inner & (np.abs(vv - 0.74) < 0.03)] = frame
        if k == 3:                      # balcony door: solid lower panel
            c[inner & (vv < 0.28) & (np.abs(fu - 0.5) >= 0.035)] = frame * 0.92
        edge = m & ((fu < 0.012) | (fu > 0.988) | (vv < 0.008) | (vv > 0.992))
        c[edge] *= 0.75
    return rgb(c)


def shutter_atlas(cell=128, seed=12) -> Image.Image:
    """Louvred shutters, one colour per column (SHUTTERS)."""
    h, w = 4 * cell, len(SHUTTERS) * cell
    v = 1 - (np.arange(h) + 0.5) / h
    u = (np.arange(w) + 0.5) / cell
    uu, vv = np.meshgrid(u, v)
    fu = uu - np.floor(uu)
    slat = 0.80 + 0.20 * ((vv * 38) % 1.0 > 0.35)
    frame = (fu < 0.08) | (fu > 0.92) | (vv < 0.03) | (vv > 0.97) | (np.abs(vv - 0.5) < 0.02)
    shade = np.where(frame, 1.0, slat) * (0.92 + 0.08 * fbm((h, w), 6, 3, seed))
    base = np.array(SHUTTERS)[np.floor(uu).astype(int)]
    return rgb(base * shade[..., None])


def door_atlas(cell=256, seed=13) -> Image.Image:
    h, w = 2 * cell, DOOR_VARIANTS * cell
    u = (np.arange(w) + 0.5) / cell
    v = 1 - (np.arange(h) + 0.5) / h
    uu, vv = np.meshgrid(u, v)
    col = np.floor(uu).astype(int)
    fu = uu - col
    n = fbm((h, w), 12, 4, seed)
    c = np.zeros((h, w, 3))
    # 0: wooden door with a small window and panels
    m = col == 0
    grain = 0.85 + 0.15 * fbm((h, w), 3, 4, seed + 1, aspect=6.0)
    c[m] = (np.array([0.36, 0.24, 0.15])[None, None, :] * grain[..., None])[m]
    pane = m & (np.abs(fu - 0.5) < 0.28) & (vv > 0.62) & (vv < 0.88)
    c[pane] = _glass(fu, vv, n, 0.22, 0.78, 0.62, 0.88)[pane]
    for y0, y1 in ((0.10, 0.28), (0.34, 0.54)):
        p = m & (np.abs(fu - 0.5) < 0.30) & (vv > y0) & (vv < y1)
        c[p] *= 0.86
    c[m & (np.abs(fu - 0.86) < 0.02) & (np.abs(vv - 0.47) < 0.01)] = [0.75, 0.72, 0.6]
    # 1: aluminium glass door
    m = col == 1
    c[m] = [0.55, 0.56, 0.58]
    g = m & (np.abs(fu - 0.5) < 0.40) & (vv > 0.06) & (vv < 0.95)
    c[g] = _glass(fu, vv, n, 0.1, 0.9, 0.06, 0.95)[g]
    c[m & (np.abs(fu - 0.80) < 0.015) & (np.abs(vv - 0.5) < 0.12)] = [0.8, 0.8, 0.8]
    # 2: sectional gate (horizontal panels, stretches well)
    m = col == 2
    c[m] = (np.array([0.62, 0.63, 0.64])[None, None, :] * (0.9 + 0.1 * ((vv * 5) % 1.0 > 0.06))[..., None])[m]
    return rgb(c)


def railing_texture(size=256) -> Image.Image:
    """Balcony railing: top and bottom rail with balusters; alpha cuts out the gaps (1 m x 1 m)."""
    a = np.zeros((size, size, 4))
    u = (np.arange(size) + 0.5) / size
    v = 1 - (np.arange(size) + 0.5) / size
    uu, vv = np.meshgrid(u, v)
    solid = (vv > 0.93) | ((vv > 0.06) & (vv < 0.10)) | ((uu * 9) % 1.0 < 0.16)
    a[..., :3] = np.array([0.28, 0.29, 0.30])
    a[..., 3] = solid
    return rgba(a)


def industrial_wall_texture(size=512, seed=3) -> Image.Image:
    u = (np.arange(size) + 0.5) / size
    ribs = 0.5 + 0.5 * np.cos(u * 2 * np.pi * 12)
    n = fbm(size, 8, 4, seed)
    c = np.array([0.62, 0.64, 0.65])[None, None, :] * (0.84 + 0.10 * ribs[None, :, None] + 0.08 * n[..., None])
    return rgb(c)


def glass_facade_texture(size=512, seed=5) -> Image.Image:
    """4 m x 4 m of a glass curtain wall (office towers): three panes per 4 m with aluminium mullions,
    one floor with a dark spandrel band, the glass slightly varied (reflections of the sky)."""
    u = (np.arange(size) + 0.5) / size * 4.0
    v = (np.arange(size) + 0.5) / size * 4.0
    n = fbm(size, 6, 4, seed)
    sky = np.clip(0.55 + 0.45 * (1 - v / 4.0), 0, 1)[:, None]          # brighter towards the top of a floor
    # (the old 0.15-0.26 glass read as black holes under AC's light: blue-grey sky reflection instead)
    glass = np.array([0.33, 0.43, 0.52])[None, None, :] * (0.80 + 0.30 * sky[..., None] + 0.20 * n[..., None])
    spandrel = (v % 4.0) < 0.55
    glass[spandrel] = np.array([0.42, 0.45, 0.48]) * (0.9 + 0.2 * n[spandrel][..., None])
    mull_u = np.abs(((u + 0.6667) % 1.3333) - 0.6667) < 0.035
    mull_v = np.abs(v % 4.0 - 0.55) < 0.04
    alu = np.array([0.58, 0.60, 0.62])
    glass[:, mull_u] = alu
    glass[mull_v, :] = alu
    return rgb(np.clip(glass, 0, 1))


def parking_deck_texture(size=512, seed=6) -> Image.Image:
    """4 m x 4 m of a multi-storey car park facade: concrete slab edge and parapet band, the dark open
    deck behind, columns every 4 m (one floor per 4 m texture height)."""
    u = (np.arange(size) + 0.5) / size * 4.0
    v = (np.arange(size) + 0.5) / size * 4.0          # (image rows: top of the floor first)
    n = fbm(size, 10, 4, seed)
    # open deck: shaded concrete inside (a 0.07 black band per floor read as black windows), the ceiling
    # darker than the back of the deck
    depth = np.clip(v / 2.55, 0, 1)[:, None, None]
    img = np.array([0.20, 0.20, 0.205])[None, None, :] * (0.55 + 0.45 * depth) * (0.85 + 0.3 * n[..., None])
    band = (v > 2.55)                                  # slab edge + parapet (lower 1.45 m of the floor)
    img[band] = np.array([0.60, 0.59, 0.56]) * (0.88 + 0.2 * n[band][..., None])
    col = np.abs(u - 2.0) < 0.18
    img[:, col] = np.array([0.56, 0.55, 0.52]) * (0.9 + 0.15 * n[:, col][..., None])
    lip = np.abs(v - 2.55) < 0.03
    img[lip] *= 0.6
    return rgb(np.clip(img, 0, 1))


def roof_tile_texture(color=ROOFS[0], size=512, seed=4) -> Image.Image:
    """2 m x 2 m of clay tiles (or fibre-cement slates for grey colours)."""
    v = (np.arange(size) + 0.5) / size
    u = (np.arange(size) + 0.5) / size
    rows = (v * 6) % 1.0
    shade = 0.70 + 0.30 * rows ** 0.7
    col = ((u[None, :] * 9 + (np.floor(v * 6)[:, None] % 2) * 0.5) % 1.0)
    seams = np.where(col < 0.05, 0.75, 1.0)
    n = fbm(size, 16, 5, seed)
    var = fbm(size, 9, 2, seed + 9)
    base = np.array(color)[None, None, :] * (0.88 + 0.24 * var[..., None])
    return rgb(base * (shade[:, None] * seams * (0.9 + 0.2 * n))[..., None])


def noise_texture(color, size=256, contrast=0.25, cells=8, seed=0) -> Image.Image:
    n = fbm(size, cells, 5, seed)
    return rgb(np.array(color)[None, None, :] * (1 - contrast / 2 + contrast * n[..., None]))



# -- roadside ---------------------------------------------------------------------------

def verge_texture(detail: Image.Image | None = None, w=512, h=1024, seed=41) -> Image.Image:
    """Verge strip, u across (0 = road edge, 1 = 1.55 m out), v along (4 m): a band of compacted
    gravel, then mown grass whose alpha frays out into the aerial photo. `detail` (grey, mean 0.5,
    e.g. Kunos Grass19) gives the grass real structure."""
    u = (np.arange(w) + 0.5) / w
    n = fbm((h, w), 8, 5, seed, aspect=h / w * 0.39)
    clump = fbm((h, w), 4, 3, seed + 7, aspect=h / w * 0.39)
    if detail is not None:
        g = np.asarray(detail.convert("L").resize((w, w))).astype(float) / 255
        g = np.vstack([g] * (h // w))
    else:
        g = 0.5 + 0.25 * (fbm((h, w), 32, 4, seed + 3) - 0.5)
    grass = np.array([0.27, 0.35, 0.15])[None, None, :] * (0.80 + 0.35 * clump[..., None]) * (2 * g[..., None])
    grass = grass + np.array([0.06, 0.04, 0.0]) * np.clip(0.55 - clump, 0, 1)[..., None]   # dry patches
    gravel = np.array([0.46, 0.44, 0.40])[None, None, :] * (0.75 + 0.5 * n[..., None])
    edge = 0.20 + 0.10 * (n - 0.5)                     # gravel / grass border, ragged
    t = np.clip((u[None, :] - edge) / 0.08, 0, 1)[..., None]
    c = gravel * (1 - t) + grass * t
    fray = 0.72 + 0.30 * (fbm((h, w), 16, 4, seed + 11, aspect=h / w * 0.39) - 0.5) + 0.06 * (g - 0.5)
    alpha = (u[None, :] < fray).astype(float)
    return rgba(np.dstack([c, alpha]))


def guardrail_texture(w=256, h=128) -> Image.Image:
    """Galvanised W-beam, u along (4 m), v across the 0.33 m profile: two bulges, darker folds."""
    v = (np.arange(h) + 0.5) / h
    prof = 0.5 + 0.5 * np.cos(v * 2 * np.pi * 2)
    n = fbm((h, w), 12, 3, 51)
    c = np.array([0.56, 0.58, 0.59])[None, None, :] * (0.62 + 0.38 * prof[:, None, None]) * (0.92 + 0.12 * n[..., None])
    bolts = ((np.arange(w) + 0.5) / w * 2 % 1.0 < 0.02)[None, :] & (np.abs(v - 0.5) < 0.06)[:, None]
    c[bolts] *= 0.5
    return rgb(c)


def delineator_texture(size=256) -> Image.Image:
    """Delineator post atlas (see roadside._delineator). Rows: metres below the post's top over its
    1.2 m (row 0 = top); u quarters: white rectangle | two white dots | plain band | orange
    rectangle. The black band lies 0.05-0.27 m below the top."""
    below = (np.arange(size) + 0.5) / size * 1.2
    u = (np.arange(size) + 0.5) / size
    bb, uu = np.meshgrid(below, u, indexing="ij")
    face = np.minimum((uu * 4).astype(int), 3)
    fu = uu * 4 - face
    c = np.zeros((size, size, 3)) + 0.86
    band = (bb > 0.05) & (bb < 0.27)
    c[band] = 0.04
    white, amber = np.array([0.93, 0.93, 0.90]), np.array([0.96, 0.55, 0.05])
    rect = band & (np.abs(fu - 0.5) < 0.17) & (bb > 0.09) & (bb < 0.23)
    dot = lambda b0: ((fu - 0.5) / 0.19) ** 2 + ((bb - b0) / 0.022) ** 2 < 1   # noqa: E731
    dots = band & (face == 1) & (dot(0.1225) | dot(0.1975))
    c[rect & (face == 0)] = white
    c[dots] = white
    c[rect & (face == 3)] = amber
    c *= (0.97 + 0.03 * np.cos(fu * np.pi * 2))[..., None]
    return rgb(c)


def kerb_texture(w=512, h=256, seed=71) -> Image.Image:
    """Granite kerb stones, u along (2 m: two 1 m stones with a joint), v across the faces."""
    n = fbm((h, w), 24, 4, seed)
    speck = tile_noise((h, w), 128, seed + 5)
    c = np.array([0.48, 0.48, 0.46])[None, None, :] * (0.82 + 0.22 * n[..., None] + 0.10 * (speck[..., None] - 0.5))
    u = (np.arange(w) + 0.5) / w
    joint = ((u * 2) % 1.0 < 0.012)[None, :]
    c[np.broadcast_to(joint, (h, w))] *= 0.55
    return rgb(c)
