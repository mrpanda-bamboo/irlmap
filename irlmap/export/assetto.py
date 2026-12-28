"""Assetto Corsa track exporter.

AC world space: x = east, y = up, z = south (verified against the run
direction of nine Kunos circuits). Start/pit nodes face along their local +Z.
The track is split over several .kn5 files listed in models.ini:

    <id>.kn5        roads (physics ROAD/GRAVEL) and the AC_* spawn nodes
    terrain.kn5     ground tiles with orthophoto textures (physics GROUND)
    objects.kn5     buildings (physics WALL) and trees
"""

from __future__ import annotations

import json
import math
import os
import shutil
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .. import course as course_mod
from .. import dds, kunos, treetex
from .. import textures as tex
from ..geo import TILE
from ..mesh import Mesh
from ..sources import imagery
from ..scene import paved as paved_mod
from ..scene import roads as roads_mod
from ..scene import solid
from ..scene.roads import ribbons
from ..scene import trees as trees_mod
from ..scene.trees import CROWN
from . import ailine, kn5
from .. import parallel
from ..version import GENERATOR, VERSION

SURFACES = """[SURFACE_0]
KEY=ROAD
FRICTION=0.98
DAMPING=0
WAV=
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=0
BLACK_FLAG_TIME=0
IS_VALID_TRACK=1
SIN_HEIGHT=0
SIN_LENGTH=0
IS_PITLANE=0
VIBRATION_GAIN=0
VIBRATION_LENGTH=0

[SURFACE_1]
KEY=GROUND
FRICTION=0.75
DAMPING=0.05
WAV=grass.wav
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=0.8
BLACK_FLAG_TIME=0
IS_VALID_TRACK=1
SIN_HEIGHT=0.02
SIN_LENGTH=0.6
IS_PITLANE=0
VIBRATION_GAIN=0.15
VIBRATION_LENGTH=0.6

[SURFACE_2]
KEY=GRAVEL
FRICTION=0.82
DAMPING=0.02
WAV=
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=0.6
BLACK_FLAG_TIME=0
IS_VALID_TRACK=1
SIN_HEIGHT=0.01
SIN_LENGTH=0.4
IS_PITLANE=0
VIBRATION_GAIN=0.1
VIBRATION_LENGTH=0.5
"""


def to_ac(p: np.ndarray) -> np.ndarray:
    """Local (x east, y north, z up) -> AC (x east, y up, z south)."""
    p = np.asarray(p, dtype=np.float64)
    return np.column_stack([p[:, 0], p[:, 2], -p[:, 1]])


def _mat(name, shader, textures, alpha_tested=False, **props):
    base = {"ksAmbient": 0.4, "ksDiffuse": 0.4, "ksSpecular": 0.0, "ksSpecularEXP": 10.0,
            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}
    base.update(props)
    return kn5.Material(name, shader, base, textures, alpha_tested=alpha_tested)


def _normal_map(img: Image.Image, strength: float) -> Image.Image:
    """Tangent-space normal map from a diffuse texture: its brightness read as relief (darker =
    deeper: joints, pores, cracks), slightly blurred so photo noise does not turn into grit."""
    from PIL import ImageFilter
    g = img.convert("L").filter(ImageFilter.GaussianBlur(max(0.6, img.width / 512)))
    h = np.asarray(g, np.float32) / 255
    return tex.normal_from_height(h - h.mean(), strength)


def _nm_mat(w, name, diffuse, img, strength, **props):
    """ksPerPixelNM material with a normal map made from its diffuse image (see _normal_map)."""
    w.texture(f"{name}_nm.dds", dds.encode_dxt1(_normal_map(img, strength)))
    return w.material(_mat(name, "ksPerPixelNM", {"txDiffuse": diffuse, "txNormal": f"{name}_nm.dds"}, **props))


def _mesh_nodes(w: kn5.Writer, mesh: Mesh, prefix: str, mat_ids: dict, offset=(0.0, 0.0, 0.0), **kw):
    """Convert a Mesh (local frame) into kn5 mesh nodes, one per material, split at 65k vertices."""
    nodes = []
    ox, oy, oz = offset
    for mat, part in mesh.parts.items():
        if not part.indices:
            continue
        pos = np.asarray(part.positions, np.float64) + (ox, oy, oz)
        nrm = np.asarray(part.normals, np.float64)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        uv = np.asarray(part.uvs, np.float64)
        idx = np.asarray(part.indices, np.int64)
        pos, nrm, uv, idx = _weld(pos, nrm, uv, idx)
        runs = _solid_chunks(pos, idx) if prefix[:1] == "1" else _chunks(idx)       # 1...: the car touches it
        for k, sub in enumerate(runs):
            used, remap = np.unique(sub, return_inverse=True)
            nodes.append(kn5.mesh_node(f"{prefix}_{mat}_{k}", to_ac(pos[used]), to_ac(nrm[used]), uv[used],
                                       remap.reshape(-1, 3), mat_ids[mat], **kw))
    return nodes


MAX_VERTS = 64000
SOLID_TRIS, SOLID_BLOCK = 12000, 128.0


def _solid_chunks(pos, idx):
    """Collision meshes in blocks of SOLID_BLOCK m with at most SOLID_TRIS triangles. Wheels sink through
    parts of a huge mesh although a ray hits it (paving of 107000 triangles across the whole city: the car
    sank at 18 of 50 places; the same paving in small blocks: 0 of 130, tools/solidtest.py)."""
    tris = np.asarray(idx).reshape(-1, 3)
    key = np.floor(np.asarray(pos)[tris][:, :, :2].mean(axis=1) / SOLID_BLOCK).astype(np.int64)
    order = np.lexsort((key[:, 1], key[:, 0]))
    tris, key = tris[order], key[order]
    cut = np.r_[0, np.flatnonzero((np.diff(key, axis=0) != 0).any(axis=1)) + 1, len(tris)]
    for a, b in zip(cut[:-1], cut[1:]):
        n = -(-(b - a) // SOLID_TRIS)
        for part in np.array_split(tris[a:b], n):
            yield part.reshape(-1)


def _weld(pos, nrm, uv, idx):
    """Share equal vertices (position to 1 mm, normal, uv): Mesh.add_tri writes 3 per triangle, so
    objects.kn5 held 17 M vertices for 5.8 M triangles (3x the meshes, ~750 MB)."""
    if len(pos) < 4:
        return pos, nrm, uv, idx
    key = np.column_stack([np.round(pos * 1000), np.round(nrm * 1000), np.round(uv * 10000)]).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    return pos[first], nrm[first], uv[first], inv[idx.reshape(-1)].reshape(idx.shape)


def _chunks(idx, step=2000):
    """Triangle runs whose vertices stay under MAX_VERTS (16-bit indices), as long as possible."""
    tris = idx.reshape(-1, 3)
    s, n = 0, len(tris)
    while s < n:
        e = min(n, s + MAX_VERTS // 3)          # always fits
        while e < n:
            e2 = min(n, e + step)
            if len(np.unique(tris[s:e2])) > MAX_VERTS:
                break
            e = e2
        yield tris[s:e].reshape(-1)
        s = e


def _dummy(name, pos_local, heading):
    """AC_* node: rows are X, Y (up), Z (forward), translation."""
    dx, dy = heading
    f = np.array([dx, 0.0, -dy])
    f /= np.linalg.norm(f)
    up = np.array([0.0, 1.0, 0.0])
    x = np.cross(up, f)
    t = to_ac(np.array([pos_local]))[0]
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3], m[3, :3] = x, up, f, t
    return kn5.Node(name, 1, m.astype(np.float32))


# -- terrain -----------------------------------------------------------------
KNEE = 0.42   # aerial photos already contain sunlight; above this luminance highlights are compressed


SHADOW_RATIO = 0.62    # darker than this share of the brightness around it: a cast shadow
SHADOW_LIFT = 0.7      # share of the way to the surrounding brightness that a shadow is lifted
SHADOW_MAX_GAIN = 2.4


def _deshadow(a: np.ndarray) -> np.ndarray:
    """Lighten the cast shadows baked into the aerial photo (houses, trees and walls throw them to
    the north-west at the time of the flight; in game the sun stands elsewhere and AC adds its own
    shadows, so they read as dark stains, double shadows). A pixel much darker than its
    surroundings (about 8 m) is lifted towards them and its blue cast taken out. Forest stays as it
    is (dark all around) and so do small dark things (a gentle, smooth mask)."""
    from PIL import ImageFilter
    h, w = a.shape[:2]
    if min(h, w) < 32:
        return a
    lum = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    big = max(2.0, w / 16.0)
    L = Image.fromarray(np.clip(lum * 255, 0, 255).astype(np.uint8))
    around = np.asarray(L.filter(ImageFilter.GaussianBlur(big)), np.float32) / 255
    # the surroundings as the lit ground sees them: the brighter of the local mean and its blur
    lit = np.maximum(around, np.asarray(L.filter(ImageFilter.GaussianBlur(big * 2)), np.float32) / 255)
    ratio = lum / np.maximum(lit, 1e-3)
    m = np.clip((SHADOW_RATIO - ratio) / 0.25, 0, 1) * np.clip((0.30 - lum) / 0.12, 0, 1) * np.clip((lit - 0.12) / 0.08, 0, 1)
    M = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(max(1.0, w / 256.0)))
    m = np.asarray(M, np.float32) / 255
    gain = np.minimum(lit * 0.85 / np.maximum(lum, 1e-3), SHADOW_MAX_GAIN)
    g = 1 + m * SHADOW_LIFT * np.maximum(gain - 1, 0)
    out = a * g[..., None]
    out[..., 2] *= 1 - 0.12 * m          # shadows lit by the blue sky only: warm them back
    out[..., 0] *= 1 + 0.04 * m
    return np.clip(out, 0, 1)


def _tone(img: Image.Image) -> Image.Image:
    """Compress the bright end of an aerial photo so pavements and roofs do not burn out to white
    once AC lights them again (hue kept, darks untouched)."""
    a = _deshadow(np.asarray(img.convert("RGB")).astype(np.float32) / 255)
    lum = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    over = np.maximum(lum - KNEE, 0)
    target = lum - over + over * 0.38 / (1 + over * 1.8)
    a *= (target / np.maximum(lum, 1e-4))[..., None]
    return Image.fromarray(np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8))

# Grass detail repeats per terrain UV unit: a whole number of repeats between the texture borders
# (see imagery.PAD), so the detail runs on seamlessly from one tile into the next.
DETAIL_REPEATS = 50 / (1 - 2 * imagery.PAD)


ROCK_SLOPE = (0.70, 1.15)     # tan of the slope where rock starts showing / fully replaces the photo
ROCK_REPEATS = 9              # rock texture repeats per 128 m tile (~14 m)
WALL_SLOPE = (0.85, 1.25)     # in towns steep ground is a retaining wall or a pit edge: concrete, sharp edge
WALL_REPEATS = 32             # concrete repeats per 128 m tile (4 m)


def _rock_tile(rock, size, repeats=ROCK_REPEATS):
    """The rock texture repeated over one terrain texture (size x size px)."""
    k = max(1, round(size / repeats))
    one = rock.resize((k, k), Image.LANCZOS)
    out = Image.new("RGB", (size, size))
    for x in range(0, size, k):
        for y in range(0, size, k):
            out.paste(one, (x, y))
    return np.asarray(out).astype(np.float32) / 255


def _terrain_dds(rock, job) -> bytes:
    """Orthophoto tile -> tone-mapped DXT1 texture (runs in a worker process). On steep ground
    (road cuts, banks, cliffs) the photo is stretched into long streaks: there the texture turns
    into rock, with a noisy edge so it reads as outcrops rather than a painted band."""
    img, z, res = job[:3]
    urban = len(job) > 3 and job[3]
    rock, wall = rock if isinstance(rock, tuple) else (rock, None)
    img = _tone(img)
    if urban and wall is not None:
        rock, (lo, hi), reps = wall, WALL_SLOPE, WALL_REPEATS
    else:
        urban, (lo, hi), reps = False, ROCK_SLOPE, ROCK_REPEATS
    if rock is None or z is None:
        return dds.encode_dxt1(img)
    gy, gx = np.gradient(z, res)
    slope = np.hypot(gx, gy)
    if slope.max() < lo:
        return dds.encode_dxt1(img)
    w = img.width
    pad = int(round(w * imagery.PAD))
    m = np.clip((slope - lo) / (hi - lo), 0, 1)[::-1]   # row 0 = north
    mi = Image.fromarray((m * 255).astype(np.uint8)).resize((w - 2 * pad, w - 2 * pad), Image.BILINEAR)
    mask = np.pad(np.asarray(mi).astype(np.float32) / 255, pad, mode="edge")
    if urban:       # walls: a clean edge, no outcrop noise
        mask = np.clip((mask - 0.25) / 0.5, 0, 1)
    else:
        noise = tex.fbm((w, w), 24, 4, (abs(hash((int(z[0, 0] * 10), z.shape[0]))) % 9973))
        mask = np.clip(mask * 1.35 - 0.35 * (noise - 0.5) * 2 - 0.08, 0, 1)
    mask = mask * mask * (3 - 2 * mask)
    a = np.asarray(img).astype(np.float32) / 255
    # not under tree crowns (dark green in the photo): steep forest keeps its canopy
    lum = a.mean(axis=-1)
    canopy = np.clip((0.30 - lum) / 0.10, 0, 1) * (a[..., 1] > a[..., 0] * 1.04)
    if not urban:   # (in towns a steep dark-green face is a shaded bank under a bridge ramp, not forest)
        mask *= 1 - canopy
    out = a * (1 - mask[..., None]) + _rock_tile(rock, w, reps) * mask[..., None]
    return dds.encode_dxt1(Image.fromarray(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)))


# Compressed terrain textures are kept between builds: rebuilding a track (or a track next to an
# earlier one) gets the same photo tiles and heights, and the compression was the slowest export step.
# The key covers the inputs and the source of every function that shapes the texture.
DDS_CACHE_LIMIT = 4e9    # bytes; the oldest entries go first


def _dds_code_key() -> str:
    import hashlib
    import inspect
    h = hashlib.blake2b(digest_size=8)
    try:
        for fn in (_terrain_dds, _tone, _deshadow, _rock_tile, dds.encode_dxt1, dds.bc1_blocks, dds._mip_chain, tex.fbm):
            h.update(inspect.getsource(fn).encode())
    except (OSError, TypeError):          # frozen exe: no sources, the app version stands in
        h.update(VERSION.encode())
    h.update(repr((KNEE, ROCK_SLOPE, ROCK_REPEATS, WALL_SLOPE, WALL_REPEATS, imagery.PAD, SHADOW_RATIO, SHADOW_LIFT,
                   SHADOW_MAX_GAIN)).encode())
    return h.hexdigest()


def _terrain_dds_cached(shared, job) -> bytes:
    import hashlib
    rock, code, folder = shared
    img, z, res = job[:3]
    h = hashlib.blake2b(digest_size=16)
    h.update(code.encode())
    h.update(repr((img.size, img.mode, res, rock is not None, len(job) > 3 and bool(job[3]))).encode())
    h.update(img.tobytes())
    if z is not None:
        h.update(np.ascontiguousarray(z, np.float64).tobytes())
    f = Path(folder) / f"{h.hexdigest()}.dds"
    try:
        data = f.read_bytes()
        f.touch()      # (recently used: kept when the cache is trimmed)
        return data
    except OSError:
        pass
    data = _terrain_dds(rock, job)
    try:
        tmp = f.with_suffix(".tmp%d" % os.getpid())
        tmp.write_bytes(data)
        os.replace(tmp, f)
    except OSError:
        pass
    return data


def _trim_cache(folder: Path, limit: float):
    files = [(e.stat().st_mtime, e.stat().st_size, e.path) for e in os.scandir(folder) if e.is_file()]
    total = sum(f[1] for f in files)
    for _, size, path in sorted(files):
        if total <= limit:
            break
        try:
            os.remove(path)
            total -= size
        except OSError:
            pass


URBAN_VERTS = 20000     # building vertices in a tile that make it built-up (about ten houses with detail)


def _urban_tiles(roads, chunks=None):
    """Terrain tiles with a built-up street in them or next to them, or densely built themselves
    (Zürich: a tunnel cutting between office blocks had torn rock faces)."""
    out = set()
    for key, val in (chunks or {}).items():
        m = val[0] if isinstance(val, tuple) else val
        try:
            n = sum(x.vertex_count for x in m) if isinstance(m, (list, tuple)) else m.vertex_count
        except Exception:
            continue
        if n >= URBAN_VERTS:
            out.add(tuple(key))
    for r in roads:
        u = getattr(r, "urban", None)
        if u is None or not np.any(u):
            continue
        for i, j in {tuple(k) for k in np.floor(np.asarray(r.pts)[np.asarray(u, bool)] / TILE).astype(int)}:
            out.update((i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1))
    return out


def _terrain_kn5(scene, path, progress, log):
    w = kn5.Writer()
    group = kn5.Node("terrain", 1, np.eye(4, dtype=np.float32))
    w.root.children.append(group)
    detail = kunos.neutral_detail("Grass19.dds")
    if detail is not None:
        w.texture("t_detail.dds", dds.encode_dxt1(detail))
        w.texture("t_mask.dds", dds.encode_dxt1(Image.new("RGB", (16, 16), (255, 0, 0))))
    # Texture compression is the heavy part: all cores, in batches (for the progress bar).
    rock = kunos.image("mount_rocks_mid.dds")
    if rock is not None:
        rock = _albedo(rock.convert("RGB").resize((1024, 1024), Image.LANCZOS), (0.42, 0.41, 0.38))
    wall = kunos.image("Concrete2_A.dds")
    if wall is not None:
        wall = _albedo(wall.convert("RGB").resize((512, 512), Image.LANCZOS), (0.47, 0.46, 0.43))
    urban = _urban_tiles(scene.roads, getattr(scene, "building_chunks", None))
    jobs = []
    for t in scene.terrain:
        n = int(round(128 / t.res)) + 1       # (the grid; more points may follow it: tunnels.hill_caps)
        jobs.append((scene.ortho.get((t.i, t.j)) or Image.new("RGB", (64, 64), (96, 110, 80)),
                     t.positions[:n * n, 2].reshape(n, n), t.res, (t.i, t.j) in urban))
    rock = (rock, wall)
    from .. import DATA_ROOT
    folder = DATA_ROOT / "cache" / "dds"
    folder.mkdir(parents=True, exist_ok=True)
    encoded = parallel.pmap_shared(_terrain_dds_cached, (rock, _dds_code_key(), str(folder)), jobs,
                                   progress=lambda d, n: progress and progress(0.9 * d, n))
    _trim_cache(folder, DDS_CACHE_LIMIT)
    for k, t in enumerate(scene.terrain):
        name = f"t_{t.i}_{t.j}"
        w.texture(name + ".dds", encoded[k])
        if detail:
            # ksMultilayer: the mask's red channel selects detail R everywhere; multR = repeats per tile.
            mid = w.material(_mat(name, "ksMultilayer", {"txDiffuse": name + ".dds", "txMask": "t_mask.dds",
                                                         "txDetailR": "t_detail.dds", "txDetailG": "t_detail.dds",
                                                         "txDetailB": "t_detail.dds", "txDetailA": "t_detail.dds"},
                                  ksAmbient=0.26, ksDiffuse=0.22, ksSpecular=0.0, multR=DETAIL_REPEATS, multG=1.0,
                                  multB=1.0, multA=1.0, magicMult=1.0))
        else:
            mid = w.material(_mat(name, "ksPerPixel", {"txDiffuse": name + ".dds"},
                                  ksAmbient=0.26, ksDiffuse=0.22, ksSpecular=0.0))
        tri = t.indices if getattr(t, "shown", None) is None else t.shown       # (without what lies under paving)
        if len(tri):
            used, remap = np.unique(np.asarray(tri), return_inverse=True)
            group.children.append(kn5.mesh_node(f"1GROUND_{name}", to_ac(t.positions[used]), to_ac(t.normals[used]),
                                                t.uvs[used], remap.reshape(np.asarray(tri).shape), mid, lod_in=0.0,
                                                lod_out=LOD0_OUT))
        # middle and far levels (4 m / 8 m grids of the finished tile, with skirts): the 1 m grid
        # out to 1200 m was 16 M triangles, too much for VR
        if t.mid is not None:
            mp, mn, muv, mi = t.mid
            group.children.append(kn5.mesh_node(f"mid_{name}", to_ac(mp), to_ac(mn), muv, mi, mid,
                                                lod_in=LOD0_OUT, lod_out=LOD_MID_OUT, cast_shadows=False))
        lp, ln, luv, li = t.lod
        group.children.append(kn5.mesh_node(f"lod_{name}", to_ac(lp), to_ac(ln), luv, li, mid,
                                            lod_in=LOD_MID_OUT if t.mid is not None else LOD0_OUT,
                                            lod_out=40000.0, cast_shadows=False))
        if progress:
            progress(len(scene.terrain) * (0.9 + 0.1 * (k + 1) / len(scene.terrain)), len(scene.terrain))
    # distant land: no collision, no shadows, seen from everywhere
    for b in getattr(scene, "far", None) or []:
        w.texture(b.name + ".dds", dds.encode_dxt1(_tone(b.image)))
        mid = w.material(_mat(b.name, "ksPerPixel", {"txDiffuse": b.name + ".dds"},
                              ksAmbient=0.26, ksDiffuse=0.22, ksSpecular=0.0))
        group.children.append(kn5.mesh_node(b.name, to_ac(b.positions), to_ac(b.normals), b.uvs, b.indices, mid,
                                            lod_in=0.0, lod_out=60000.0, cast_shadows=False))
    w.write(path)
    log(f"Terrain: {len(scene.terrain)} tiles, {len(getattr(scene, 'far', None) or [])} distant land blocks, "
        f"{path.stat().st_size / 1e6:.0f} MB")


# -- roads and spawn nodes ------------------------------------------------------
def _road_material(w, name, cache):
    if name in cache:
        return cache[name]
    if name == "road_gravel":
        width, style, lanes = 3.0, "gravel", 1
    elif name == "pave_asphalt":      # parking lots and squares: road asphalt without wheel tracks
        width, style, lanes = paved_mod.UV_ASPHALT, "area", 1
    else:
        tail = name.rsplit("_w", 1)[1]
        width = int(tail.split("_m")[0]) / 2
        style = ("plain" if name.startswith("road_plain") else "ring" if name.startswith("road_ring")
                 else "2way" if "2way" in name else "oneway")
        lanes = int(name.split("_ow")[1][0]) if "_ow" in name else (1 if style == "ring" else
                                                                    4 if "2way4" in name else 2)
    mark = name.rsplit("_m", 1)[1] if "_m" in name.rsplit("_w", 1)[-1] else ""
    opts = {}
    if mark:       # e.g. d6e1cr: centre line type, edge lines, Velostreifen side
        opts = {"centre": mark[:2], "edges": mark[3] == "1",
                "cycle": {"l": "left", "r": "right", "b": "both"}.get(mark[5:6], ""), "tile": tex.tile_m(name)}
    # (one seed per road type, not per marking: the asphalt looks the same where the line type changes)
    seed = zlib.crc32(name.split("_m")[0].encode()) % 997
    d, n, m, paint = tex.road_textures(width, style, lanes, seed=seed, **opts)
    detail = kunos.asphalt_detail(width)
    if detail is not None:
        # Photo aggregate from the Kunos asphalt as a detail layer: AC multiplies the detail into the
        # diffuse where diffuse alpha is 0, so the base is lifted by the detail's mean brightness and
        # painted lines (alpha up) keep their colour.
        keep = 0.15 if style == "gravel" else 0.0
        a = np.clip(keep + 0.75 * paint, 0, 1)
        lift = 1.0 + (1.0 / kunos.detail_mean() - 1.0) * (1 - a)
        rgb_ = np.clip(np.asarray(d).astype(np.float32) * lift[..., None], 0, 255)
        d = Image.fromarray(np.dstack([rgb_, a * 255]).astype(np.uint8), "RGBA")
        w.texture(name + ".dds", dds.encode_dxt5(d))
        dd, dn = detail
        w.texture(name + "_detail.dds", dds.encode_dxt1(dd))
        w.texture(name + "_detail_nm.dds", dds.encode_dxt1(dn))
    else:
        w.texture(name + ".dds", dds.encode_dxt1(d))
    w.texture(name + "_nm.dds", dds.encode_dxt1(n))
    # (gloss only: it has no fine detail, half the size of the other two is plenty)
    w.texture(name + "_map.dds", dds.encode_dxt1(m.resize((max(4, m.width // 2), max(4, m.height // 2)), Image.BOX)))
    if detail is not None:
        mid = w.material(_mat(name, "ksPerPixelMultiMap_NMDetail",
                              {"txDiffuse": name + ".dds", "txNormal": name + "_nm.dds",
                               "txMaps": name + "_map.dds", "txDetail": name + "_detail.dds",
                               "txNormalDetail": name + "_detail_nm.dds"},
                              ksAmbient=0.32, ksDiffuse=0.32, ksSpecular=0.12, ksSpecularEXP=25.0,
                              fresnelC=0.0, fresnelEXP=3.0, fresnelMaxLevel=0.1, isAdditive=0.0,
                              useDetail=1.0, detailUVMultiplier=kunos.DETAIL_UV, shadowBiasMult=0.0,
                              detailNormalBlend=0.6))
        cache[name] = mid
        return mid
    mid = w.material(_mat(name, "ksPerPixelMultiMap",
                          {"txDiffuse": name + ".dds", "txNormal": name + "_nm.dds",
                           "txMaps": name + "_map.dds", "txDetail": name + "_map.dds"},
                          ksAmbient=0.32, ksDiffuse=0.32, ksSpecular=0.12, ksSpecularEXP=25.0,
                          fresnelC=0.0, fresnelEXP=3.0, fresnelMaxLevel=0.1, nmObjectSpace=0.0,
                          isAdditive=0.0, useDetail=0.0, detailUVMultiplier=1.0, shadowBiasMult=0.0,
                          damageZones=0.0, dirt=0.0, sunSpecular=0.0, sunSpecularEXP=0.0))
    cache[name] = mid
    return mid


def _main_kn5(scene, path, log):
    w = kn5.Writer()
    roads = kn5.Node("roads", 1, np.eye(4, dtype=np.float32))
    w.root.children.append(roads)
    cache = {}
    count = 0
    # Route and main roads keep one mesh per piece (the road checks name them by road); the many
    # small side roads are merged per material and 256 m block: one draw call instead of dozens.
    merged: dict = {}
    parts = ((f"{name}f" if k else name, r, mat, part)       # widened strips: "<name>f"
             for name, r, mesh in ribbons(scene.roads)
             for k, (mat, part) in enumerate(mesh.parts.items()))
    for name, r, mat, part in parts:
        if not part.indices:
            continue
        mid = _road_material(w, mat, cache)
        surface = "GRAVEL" if r.surface == "gravel" else "ROAD"
        pos = np.asarray(part.positions, np.float64)
        if getattr(scene, "smooth", None) is not None:
            pos = scene.smooth.apply(pos)
        nrm = np.asarray(part.normals, np.float64)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        count += 1
        if not (r.on_route or r.marked or r.ring or r.bridge) and r.priority <= MERGE_PRIO:
            key = (surface, mat) + tuple(np.floor(pos[:, :2].mean(axis=0) / (TILE * BLOCK)).astype(int))
            merged.setdefault(key, []).append((pos, nrm, np.asarray(part.uvs, np.float64),
                                               np.asarray(part.indices, np.int64)))
            continue
        roads.children.append(kn5.mesh_node(f"1{surface}_{name}", to_ac(pos), to_ac(nrm), part.uvs,
                                            part.indices, mid, lod_out=4000.0))
    # (no material name in the mesh name: AC reads the surface from it, "road_gravel" made
    # 1GRAVEL_ meshes ambiguous, "CAN BE: GRAVEL ROAD")
    for m, ((surface, mat, bx, by), items) in enumerate(sorted(merged.items())):
        mid = _road_material(w, mat, cache)
        P, N, U, I, base = [], [], [], [], 0
        for k, (pos, nrm, uv, idx) in enumerate(items):
            full = sum(np.size(i) for i in I) + np.size(idx) > 3 * SOLID_TRIS       # (see _solid_chunks)
            if P and (full or base + len(pos) > 60000):         # 16-bit indices: start the next mesh
                roads.children.append(kn5.mesh_node(f"1{surface}_m{bx}_{by}_{m}_{k}", to_ac(np.vstack(P)),
                                                    to_ac(np.vstack(N)), np.vstack(U), np.vstack(I), mid, lod_out=4000.0))
                P, N, U, I, base = [], [], [], [], 0
            P.append(pos); N.append(nrm); U.append(uv); I.append(idx + base)
            base += len(pos)
        if P:
            roads.children.append(kn5.mesh_node(f"1{surface}_m{bx}_{by}_{m}", to_ac(np.vstack(P)), to_ac(np.vstack(N)),
                                                np.vstack(U), np.vstack(I), mid, lod_out=4000.0))
    if scene.paved is not None and not scene.paved.is_empty():
        ids = {}
        ids["pave_asphalt"] = _road_material(w, "pave_asphalt", cache)
        for mat, src, colour in (("pave_concrete", "Concrete2_A.dds", (0.50, 0.49, 0.46)),
                                 ("pave_stones", "pavement_alb3.dds", (0.40, 0.39, 0.38))):
            img = kunos.image(src)
            img = _albedo(img.resize((1024, 1024 if img.height >= 1024 else 512)), colour) if img is not None \
                else tex.noise_texture(colour, size=512, cells=32, seed=31)
            w.texture(mat + ".dds", dds.encode_dxt1(img))
            ids[mat] = _nm_mat(w, mat, mat + ".dds", img, 4.0 if mat == "pave_stones" else 2.5,
                               ksAmbient=0.30, ksDiffuse=0.30, ksSpecular=0.08, ksSpecularEXP=20.0)
        roads.children += _mesh_nodes(w, scene.paved, "1ROAD_paved", ids, lod_out=2500.0)
        if getattr(scene, "skirts", None) is not None:
            roads.children += _mesh_nodes(w, scene.skirts, "apron", ids, lod_out=250.0, cast_shadows=False)
    sp = scene.spawn
    for nm in ("AC_START_0", "AC_PIT_0", "AC_HOTLAP_START_0"):
        w.root.children.append(_dummy(nm, (sp.x, sp.y, sp.z + 0.4), (sp.dx, sp.dy)))
    # more places for AI cars (opponents or traffic): AC needs one start and one pit place per car
    for k, q in enumerate(getattr(scene, "slots", []) or [], start=1):
        for nm in (f"AC_START_{k}", f"AC_PIT_{k}"):
            w.root.children.append(_dummy(nm, (q.x, q.y, q.z + 0.4), (q.dx, q.dy)))
    w.write(path)
    log(f"Roads: {count} surface pieces, {len(cache)} marking styles")


# -- buildings and trees ---------------------------------------------------------

def _building_materials(w):
    ids = {}

    def plain(name, img, nm=0.0, **props):
        w.texture(f"{name}.dds", dds.encode_dxt1(img))
        p = {"ksAmbient": 0.31, "ksDiffuse": 0.28}
        p.update(props)
        if nm:      # relief from a normal map: plaster grain, roof tile rows, stone joints
            ids[name] = _nm_mat(w, name, f"{name}.dds", img, nm, **p)
        else:
            ids[name] = w.material(_mat(name, "ksPerPixel", {"txDiffuse": f"{name}.dds"}, **p))

    for i, (c, _, _) in enumerate(tex.FACADES):
        plain(f"irl_wall_{i}", tex.plaster_texture(c, seed=i), nm=2.0, ksSpecular=0.03)
    plain("irl_wall_ind", tex.industrial_wall_texture(), nm=3.0, ksSpecular=0.15, ksSpecularEXP=20.0)
    plain("irl_wall_parking", tex.parking_deck_texture(), nm=1.5, ksSpecular=0.04)
    # glass towers: strong highlight + environment reflection (Prime Tower was a concrete block)
    w.texture("irl_wall_glass.dds", dds.encode_dxt1(tex.glass_facade_texture()))
    ids["irl_wall_glass"] = w.material(_mat("irl_wall_glass", "ksPerPixelReflection", {"txDiffuse": "irl_wall_glass.dds"},
                                            ksAmbient=0.30, ksDiffuse=0.26, ksSpecular=0.85, ksSpecularEXP=160.0,
                                            fresnelC=0.18, fresnelEXP=3.0, fresnelMaxLevel=0.75, isAdditive=0.0))
    for i, c in enumerate(tex.ROOFS):
        plain(f"irl_roof_tile_{i}", tex.roof_tile_texture(c, seed=4 + i), nm=4.0, ksSpecular=0.05)
    plain("irl_plinth", tex.noise_texture((0.50, 0.49, 0.46), cells=20, contrast=0.3, seed=21), nm=3.0)
    plain("irl_d_stone", tex.noise_texture((0.66, 0.65, 0.62), cells=12, contrast=0.2, seed=22), nm=3.0)
    plain("irl_d_wood", tex.noise_texture((0.30, 0.21, 0.14), cells=6, contrast=0.3, seed=23))
    plain("irl_d_metal", tex.noise_texture((0.42, 0.42, 0.40), cells=8, contrast=0.15, seed=24),
          ksSpecular=0.35, ksSpecularEXP=30.0)
    # (a strong sun highlight on thousands of flat panes flickered from window to window while moving:
    #  a soft highlight and a little sky reflection read as glass and stay calm)
    w.texture("irl_d_window.dds", dds.encode_dxt1(tex.window_atlas()))
    ids["irl_d_window"] = w.material(_mat("irl_d_window", "ksPerPixelReflection", {"txDiffuse": "irl_d_window.dds"},
                                          ksAmbient=0.31, ksDiffuse=0.28, ksSpecular=0.18, ksSpecularEXP=40.0,
                                          fresnelC=0.04, fresnelEXP=4.0, fresnelMaxLevel=0.3, isAdditive=0.0))
    plain("irl_d_shutter", tex.shutter_atlas(), ksSpecular=0.05)
    plain("irl_d_door", tex.door_atlas(), ksSpecular=0.2, ksSpecularEXP=40.0)
    w.texture("irl_d_railing.dds", dds.encode_bgra(tex.railing_texture(), alpha_ref=128))
    ids["irl_d_railing"] = w.material(_mat("irl_d_railing", "ksPerPixelAT", {"txDiffuse": "irl_d_railing.dds"},
                                           alpha_tested=True, ksAmbient=0.27, ksDiffuse=0.26, ksAlphaRef=0.5,
                                           ksSpecular=0.2))
    w.texture("roof_flat.dds", dds.encode_dxt1(tex.noise_texture((0.45, 0.45, 0.43), cells=24, seed=5)))
    ids["irl_roof_flat"] = w.material(_mat("irl_roof_flat", "ksPerPixel", {"txDiffuse": "roof_flat.dds"},
                                           ksAmbient=0.27, ksDiffuse=0.28))
    concrete = tex.noise_texture((0.63, 0.62, 0.59), cells=16, seed=6)
    w.texture("concrete.dds", dds.encode_dxt1(concrete))
    ids["irl_concrete"] = _nm_mat(w, "irl_concrete", "concrete.dds", concrete, 2.5, ksAmbient=0.27, ksDiffuse=0.28)
    # tunnel tube: light coated concrete; lamps glow (the tube has no other light inside)
    w.texture("tunnel.dds", dds.encode_dxt1(tex.noise_texture((0.74, 0.73, 0.70), cells=10, contrast=0.15, seed=7)))
    # (sky ambient made the inside blue: little ambient, a warm glow standing in for the lamps)
    ids["irl_tunnel"] = w.material(_mat("irl_tunnel", "ksPerPixel", {"txDiffuse": "tunnel.dds"},
                                        ksAmbient=0.10, ksDiffuse=0.20, ksSpecular=0.15, ksSpecularEXP=30.0,
                                        ksEmissive=(0.30, 0.27, 0.21)))
    w.texture("tunnel_lamp.dds", dds.encode_dxt1(Image.new("RGB", (8, 8), (250, 236, 200))))
    ids["irl_tunnel_lamp"] = w.material(_mat("irl_tunnel_lamp", "ksPerPixel", {"txDiffuse": "tunnel_lamp.dds"},
                                             ksAmbient=0.4, ksDiffuse=0.3, ksEmissive=(4.0, 3.6, 2.8)))
    return ids


def _albedo(img, colour):
    """Kunos photo textures are often detail maps (mean ~0.55, multiplied onto a base colour);
    used as a diffuse texture they glow. Keep their structure, move the mean to `colour`."""
    a = np.asarray(img.convert("RGB")).astype(np.float32) / 255
    mean = a.reshape(-1, 3).mean(axis=0)
    out = np.clip(a / np.maximum(mean, 1e-3) * np.asarray(colour, np.float32), 0, 1)
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGB")


def _roadside_materials(w, ids):
    from ..scene import railways
    w.texture("rl_ballast.dds", dds.encode_dxt1(railways.ballast_texture()))
    for name in ("rl_ballast", "rl_slope"):
        ids[name] = w.material(_mat(name, "ksPerPixel", {"txDiffuse": "rl_ballast.dds"},
                                    ksAmbient=0.27, ksDiffuse=0.25, ksSpecular=0.04))
    w.texture("rl_tram.dds", dds.encode_dxt1(railways.tram_strip()))
    ids["rl_tram"] = w.material(_mat("rl_tram", "ksPerPixel", {"txDiffuse": "rl_tram.dds"},
                                     ksAmbient=0.28, ksDiffuse=0.26, ksSpecular=0.25, ksSpecularEXP=60.0))
    for name, rgb_, spec in (("rl_steel", (88, 62, 48), 0.25), ("rl_head", (176, 176, 178), 0.9)):
        w.texture(name + ".dds", dds.encode_dxt1(Image.new("RGB", (8, 8), rgb_)))
        ids[name] = w.material(_mat(name, "ksPerPixel", {"txDiffuse": name + ".dds"},
                                    ksAmbient=0.26, ksDiffuse=0.26, ksSpecular=spec, ksSpecularEXP=60.0))
    from ..scene import railinfra
    w.texture("rw_body.dds", dds.encode_dxt1(railinfra.wagon_texture()))
    ids["rw_body"] = w.material(_mat("rw_body", "ksPerPixel", {"txDiffuse": "rw_body.dds"},
                                     ksAmbient=0.28, ksDiffuse=0.27, ksSpecular=0.12, ksSpecularEXP=25.0))
    for name, rgb_, spec in (("rw_dark", (46, 43, 41), 0.08), ("cat_mast", (118, 124, 120), 0.2), ("cat_wire", (42, 40, 38), 0.1)):
        w.texture(name + ".dds", dds.encode_dxt1(Image.new("RGB", (8, 8), rgb_)))
        ids[name] = w.material(_mat(name, "ksPerPixel", {"txDiffuse": name + ".dds"},
                                    ksAmbient=0.27, ksDiffuse=0.27, ksSpecular=spec, ksSpecularEXP=30.0))
    from ..scene import barriers
    wall = barriers.wall_texture()
    w.texture("bw_wall.dds", dds.encode_dxt1(wall))
    ids["bw_wall"] = _nm_mat(w, "bw_wall", "bw_wall.dds", wall, 5.0, ksAmbient=0.29, ksDiffuse=0.29, ksSpecular=0.04)
    hedge = barriers.hedge_texture()
    w.texture("bw_hedge.dds", dds.encode_dxt1(hedge))
    ids["bw_hedge"] = _nm_mat(w, "bw_hedge", "bw_hedge.dds", hedge, 6.0, ksAmbient=0.30, ksDiffuse=0.24, ksSpecular=0.02)
    w.texture("bw_fence.dds", dds.encode_bgra(barriers.fence_texture(), alpha_ref=128))
    ids["bw_fence"] = w.material(_mat("bw_fence", "ksPerPixelAT", {"txDiffuse": "bw_fence.dds"}, alpha_tested=True,
                                      ksAmbient=0.28, ksDiffuse=0.28, ksAlphaRef=0.5, ksSpecular=0.3))
    # shelter glass: see-through (alpha blended, 30 % opaque), shiny
    w.texture("bw_glass.dds", dds.encode_bgra(Image.new("RGBA", (8, 8), (150, 175, 180, 80))))
    glass = _mat("bw_glass", "ksPerPixel", {"txDiffuse": "bw_glass.dds"},
                 ksAmbient=0.30, ksDiffuse=0.20, ksSpecular=0.9, ksSpecularEXP=120.0)
    glass.blend, glass.depth_mode = 1, 1           # alpha blend, depth read only
    ids["bw_glass"] = w.material(glass)
    w.texture("bw_hydrant.dds", dds.encode_dxt1(Image.new("RGB", (8, 8), (176, 28, 22))))
    ids["bw_hydrant"] = w.material(_mat("bw_hydrant", "ksPerPixel", {"txDiffuse": "bw_hydrant.dds"},
                                        ksAmbient=0.30, ksDiffuse=0.30, ksSpecular=0.35, ksSpecularEXP=30.0))
    # petrol stations: canopy fascia, pumps, the light panels under the canopy
    w.texture("fs_canopy.dds", dds.encode_dxt1(barriers.canopy_texture()))
    ids["fs_canopy"] = w.material(_mat("fs_canopy", "ksPerPixel", {"txDiffuse": "fs_canopy.dds"},
                                       ksAmbient=0.30, ksDiffuse=0.30, ksSpecular=0.3, ksSpecularEXP=40.0))
    w.texture("fs_pump.dds", dds.encode_dxt1(barriers.pump_texture()))
    ids["fs_pump"] = w.material(_mat("fs_pump", "ksPerPixel", {"txDiffuse": "fs_pump.dds"},
                                     ksAmbient=0.30, ksDiffuse=0.30, ksSpecular=0.4, ksSpecularEXP=40.0))
    w.texture("fs_light.dds", dds.encode_dxt1(Image.new("RGB", (8, 8), (240, 240, 236))))
    ids["fs_light"] = w.material(_mat("fs_light", "ksPerPixel", {"txDiffuse": "fs_light.dds"},
                                      ksAmbient=0.32, ksDiffuse=0.30, ksEmissive=(0.6, 0.6, 0.58)))
    from ..scene import fuelbays
    w.texture("fs_bay.dds", dds.encode_bgra(fuelbays.texture()))     # marked bay beside a pump (glow: irlmap_hud)
    bay = _mat("fs_bay", "ksPerPixel", {"txDiffuse": "fs_bay.dds"}, ksAmbient=0.35, ksDiffuse=0.35, ksSpecular=0.0,
               ksEmissive=(0.05, 0.35, 0.12))
    bay.blend, bay.depth_mode = 1, 1
    ids["fs_bay"] = w.material(bay)
    w.texture("rs_verge.dds", dds.encode_bgra(tex.verge_texture(kunos.neutral_detail("Grass19.dds")), alpha_ref=128))
    ids["rs_verge"] = w.material(_mat("rs_verge", "ksPerPixelAT", {"txDiffuse": "rs_verge.dds"}, alpha_tested=True,
                                      ksAmbient=0.26, ksDiffuse=0.22, ksAlphaRef=0.5, ksSpecular=0.02))
    w.texture("rs_rail.dds", dds.encode_dxt1(tex.guardrail_texture()))
    for name in ("rs_rail", "rs_metal"):
        ids[name] = w.material(_mat(name, "ksPerPixel", {"txDiffuse": "rs_rail.dds"},
                                    ksAmbient=0.28, ksDiffuse=0.28, ksSpecular=0.45, ksSpecularEXP=30.0))
    walk = kunos.image("ASPHALT_04.dds")
    if walk is not None:     # footway: the same Kunos asphalt, finer and a little lighter than the road
        walk = _albedo(walk.resize((512, 512), Image.LANCZOS), (0.30, 0.30, 0.29))
    else:
        walk = tex.noise_texture((0.34, 0.34, 0.33), size=512, cells=48, contrast=0.3, seed=61)
    w.texture("sw_walk.dds", dds.encode_dxt1(walk))
    ids["sw_walk"] = _nm_mat(w, "sw_walk", "sw_walk.dds", walk, 3.0, ksAmbient=0.30, ksDiffuse=0.30, ksSpecular=0.06)
    kerb = tex.kerb_texture()
    w.texture("sw_curb.dds", dds.encode_dxt1(kerb))
    ids["sw_curb"] = _nm_mat(w, "sw_curb", "sw_curb.dds", kerb, 3.0, ksAmbient=0.29, ksDiffuse=0.29, ksSpecular=0.08)
    w.texture("rs_post.dds", dds.encode_dxt1(tex.delineator_texture()))
    ids["rs_post"] = w.material(_mat("rs_post", "ksPerPixel", {"txDiffuse": "rs_post.dds"},
                                     ksAmbient=0.28, ksDiffuse=0.28, ksSpecular=0.2))
    rock = kunos.image("mount_rocks_mid.dds")
    rock = _albedo(rock.convert("RGB").resize((1024, 1024), Image.LANCZOS), (0.45, 0.44, 0.41)) if rock is not None         else tex.noise_texture((0.45, 0.44, 0.41), size=512, cells=24, contrast=0.4, seed=81)
    w.texture("rs_rock.dds", dds.encode_dxt1(rock))
    ids["rs_rock"] = _nm_mat(w, "rs_rock", "rs_rock.dds", rock, 6.0, ksAmbient=0.30, ksDiffuse=0.32, ksSpecular=0.05)
    w.texture("rs_paint.dds", dds.encode_dxt1(Image.new("RGB", (8, 8), (222, 222, 216))))
    ids["rs_paint"] = w.material(_mat("rs_paint", "ksPerPixel", {"txDiffuse": "rs_paint.dds"},
                                      ksAmbient=0.30, ksDiffuse=0.30, ksSpecular=0.25))
    # Roundabout island: plain concrete (Kunos photo texture, normalised like the paved squares).
    island = kunos.image("Concrete2_A.dds")
    island = _albedo(island.resize((1024, 1024)), (0.46, 0.45, 0.42)) if island is not None         else tex.noise_texture((0.46, 0.45, 0.42), size=512, cells=32, contrast=0.25, seed=71)
    w.texture("rs_island.dds", dds.encode_dxt1(island))
    ids["rs_island"] = w.material(_mat("rs_island", "ksPerPixel", {"txDiffuse": "rs_island.dds"},
                                       ksAmbient=0.30, ksDiffuse=0.30, ksSpecular=0.08, ksSpecularEXP=20.0))
    # Reflectors: retro-reflective glass shows up bright in any light, so a little self-light.
    for name, rgb_, glow in (("rs_reflector", (236, 236, 228), (1.2, 1.2, 1.1)),
                             ("rs_reflector_amber", (245, 140, 15), (1.6, 0.85, 0.12))):
        w.texture(name + ".dds", dds.encode_dxt1(Image.new("RGB", (8, 8), rgb_)))
        ids[name] = w.material(_mat(name, "ksPerPixel", {"txDiffuse": name + ".dds"},
                                    ksAmbient=0.35, ksDiffuse=0.30, ksSpecular=0.9, ksSpecularEXP=60.0,
                                    ksEmissive=glow))


def _signage_materials(w, ids, scene):
    from ..scene import signage
    w.texture("rs_paint_yellow.dds", dds.encode_dxt1(Image.new("RGB", (8, 8), (232, 182, 22))))
    ids["rs_paint_yellow"] = w.material(_mat("rs_paint_yellow", "ksPerPixel", {"txDiffuse": "rs_paint_yellow.dds"},
                                             ksAmbient=0.30, ksDiffuse=0.30, ksSpecular=0.05))
    # signs are retro-reflective: a little self-light keeps them readable in shade
    w.texture("rs_sign.dds", dds.encode_dxt1(signage.sign_atlas()))
    ids["rs_sign"] = w.material(_mat("rs_sign", "ksPerPixel", {"txDiffuse": "rs_sign.dds"},
                                     ksAmbient=0.34, ksDiffuse=0.30, ksSpecular=0.2, ksSpecularEXP=30.0,
                                     ksEmissive=(0.08, 0.08, 0.08)))
    w.texture("rs_places.dds", dds.encode_dxt1(signage.place_atlas(scene.place_names or ["-"])))
    ids["rs_places"] = w.material(_mat("rs_places", "ksPerPixel", {"txDiffuse": "rs_places.dds"},
                                       ksAmbient=0.34, ksDiffuse=0.30, ksSpecular=0.2, ksEmissive=(0.08, 0.08, 0.08)))
    w.texture("rs_tl_body.dds", dds.encode_dxt1(Image.new("RGB", (8, 8), (28, 30, 32))))
    ids["rs_tl_body"] = w.material(_mat("rs_tl_body", "ksPerPixel", {"txDiffuse": "rs_tl_body.dds"},
                                        ksAmbient=0.27, ksDiffuse=0.26, ksSpecular=0.3, ksSpecularEXP=40.0))
    w.texture("rs_bollard.dds", dds.encode_dxt1(signage.bollard_texture()))
    ids["rs_bollard"] = w.material(_mat("rs_bollard", "ksPerPixel", {"txDiffuse": "rs_bollard.dds"},
                                        ksAmbient=0.32, ksDiffuse=0.30, ksEmissive=(0.05, 0.04, 0.0)))
    grass = kunos.neutral_detail("Grass19.dds")
    g = (_albedo(grass.convert("RGB"), (0.30, 0.42, 0.18)) if grass is not None
         else tex.noise_texture((0.30, 0.42, 0.18), cells=12, seed=31))
    w.texture("rs_island_lawn.dds", dds.encode_dxt1(g))
    ids["rs_island_lawn"] = w.material(_mat("rs_island_lawn", "ksPerPixel", {"txDiffuse": "rs_island_lawn.dds"},
                                             ksAmbient=0.26, ksDiffuse=0.24))
    w.texture("rs_lamp.dds", dds.encode_dxt1(Image.new("RGB", (8, 8), (235, 232, 220))))
    ids["rs_lamp"] = w.material(_mat("rs_lamp", "ksPerPixel", {"txDiffuse": "rs_lamp.dds"},
                                     ksAmbient=0.4, ksDiffuse=0.3, ksEmissive=(0.3, 0.3, 0.28)))
    # traffic light lamps: dark glass, switched on by the irlmap_traffic app (ksEmissive)
    dim = {"red": (70, 12, 10), "amber": (80, 52, 8), "green": (10, 60, 34)}
    for colour, rgb_ in dim.items():
        w.texture(f"tl_{colour}.dds", dds.encode_dxt1(Image.new("RGB", (8, 8), rgb_)))
    for mat in scene.signage.parts:
        if mat.startswith("tl_"):
            colour = mat.rsplit("_", 1)[1]
            ids[mat] = w.material(_mat(mat, "ksPerPixel", {"txDiffuse": f"tl_{colour}.dds"},
                                       ksAmbient=0.3, ksDiffuse=0.3, ksSpecular=0.6, ksSpecularEXP=80.0))


SIGNAGE_NAMES = {"rs_paint_yellow": ("rspainty", 450.0), "rs_paint": ("rspaintw", 450.0),
                 "rs_sign": ("rssign", 600.0), "rs_places": ("rsplace", 800.0), "rs_tl_body": ("rstl", 600.0),
                 "rs_bollard": ("rsbollard", 450.0), "rs_island_lawn": ("1GROUND_isl", 700.0),
                 "rs_island": ("1ROAD_isl", 700.0), "sw_curb": ("1ROAD_curb_isl", 700.0),
                 "rs_lamp": ("rslamp", 900.0), "rs_metal": ("rsmetalp", 600.0)}


TREE_HALF_WIDTH = CROWN            # crown half width / height for conifer, broadleaf
TREES_PER_MESH = 5000              # 12 vertices per tree, stay below 65k


def _tree_arrays(trees, sel, seed=0):
    """Three crossed, double-sided quads per tree with variant UVs from a 2 × 2 atlas.

    Normals point away from the trunk axis and slightly up, so the billboards are lit
    like a rounded crown instead of a flat card."""
    p = trees.pos[sel]
    h = trees.height[sel]
    yaw = trees.yaw[sel]
    k = trees.kind[sel]
    rng = np.random.default_rng(seed)
    half = np.where(k == 0, TREE_HALF_WIDTH[0], TREE_HALF_WIDTH[1]) * h * rng.uniform(0.88, 1.12, len(h))
    if trees.clear is not None:
        # a flat card is as wide at road height as anywhere: narrower than the gap to the drawn edge
        half = np.minimum(half, np.maximum(trees.clear[sel] - trees_mod.FOLIAGE_MARGIN, 0.45 * half))
    var = rng.integers(0, 4, len(h))
    u0, v0 = (var % 2) * 0.5, (var // 2) * 0.5
    quads, uvs, nrms = [], [], []
    centre_z = p[:, 2] + h * np.where(k == 0, 0.45, 0.6)
    for a in (yaw, yaw + np.pi / 3, yaw + 2 * np.pi / 3):
        d = np.column_stack([np.cos(a), np.sin(a)]) * half[:, None]
        z0, z1 = p[:, 2] - 0.05, p[:, 2] + h
        corners = [np.column_stack([p[:, :2] - d, z0]), np.column_stack([p[:, :2] + d, z0]),
                   np.column_stack([p[:, :2] + d, z1]), np.column_stack([p[:, :2] - d, z1])]
        quads.append(np.stack(corners, 1))
        uvs.append(np.stack([np.column_stack([u0, v0 + 0.5]), np.column_stack([u0 + 0.5, v0 + 0.5]),
                             np.column_stack([u0 + 0.5, v0]), np.column_stack([u0, v0])], 1))
        n = []
        for c in corners:
            v = np.column_stack([c[:, 0] - p[:, 0], c[:, 1] - p[:, 1], (c[:, 2] - centre_z) * 0.5 + 0.35 * h])
            n.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        nrms.append(np.stack(n, 1))
    q = np.concatenate(quads)                                   # (3n, 4, 3)
    nq = len(q)
    base = (np.arange(nq) * 4)[:, None]
    front = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]])
    back = front[:, [0, 2, 1]]
    return (q.reshape(-1, 3), np.concatenate(nrms).reshape(-1, 3), np.concatenate(uvs).reshape(-1, 2),
            np.concatenate([front, back]))


TREE3D_REACH = 40.0      # trees within this distance of the route are real 3D trees
TREE3D_AREA_EDGE = 25.0  # area tracks (no route): trees this close to any road edge are 3D
LOD0_OUT, LOD_MID_OUT = 450.0, 1500.0   # terrain: full grid, 4 m grid, then 8 m grid
MERGE_PRIO = 5          # side roads up to this priority (not on the route) share meshes per block
BLOCK = 2               # building and tree meshes: 2 x 2 terrain tiles (256 m) per mesh
TREE3D_RANGE = 220.0     # beyond this the 3D tree hands over to its billboard
TREES3D_PER_MESH = 130   # <= 500 vertices per conifer (10 x 6 bent boughs), stay below 65k


def _near_route(points, route, reach):
    """Mask of points within reach (m) of the route polyline (bucketed, no scipy)."""
    if route is None or len(route) < 2:
        return np.zeros(len(points), bool)
    seg = np.linalg.norm(np.diff(route, axis=0), axis=1)
    k = np.maximum(1, np.ceil(seg / 2.0)).astype(int)
    dense = np.concatenate([route[i] + np.linspace(0, 1, k[i], endpoint=False)[:, None] * (route[i + 1] - route[i])
                            for i in range(len(route) - 1)] + [route[-1:]])
    cell = reach
    grid = {}
    for p in dense:
        grid.setdefault((int(p[0] // cell), int(p[1] // cell)), []).append(p)
    grid = {c: np.array(v) for c, v in grid.items()}
    out = np.zeros(len(points), bool)
    keys = np.floor(points[:, :2] / cell).astype(int)
    for i, (cx, cy) in enumerate(keys):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                g = grid.get((cx + dx, cy + dy))
                if g is not None and (((g - points[i, :2]) ** 2).sum(1) < reach * reach).any():
                    out[i] = True
                    break
            if out[i]:
                break
    return out


class _Cards:
    """Collects double-sided quads (4 corners each) for many trees at once."""

    def __init__(self):
        self.q, self.n, self.uv = [], [], []

    def add(self, corners, normals, uvs):
        """corners (N, 4, 3), normals (N, 4, 3) or (N, 3), uvs (N, 4, 2)."""
        normals = np.asarray(normals, float)
        if normals.ndim == 2:
            normals = np.repeat(normals[:, None, :], 4, axis=1)
        normals = normals / np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-9)
        self.q.append(corners)
        self.n.append(normals)
        self.uv.append(uvs)

    def arrays(self):
        q = np.concatenate(self.q, axis=0)            # card-major: all trees' card 0, then card 1 ...
        nq = len(q)
        base = (np.arange(nq) * 4)[:, None]
        front = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]])
        return (q.reshape(-1, 3), np.concatenate(self.n).reshape(-1, 3), np.concatenate(self.uv).reshape(-1, 2),
                np.concatenate([front, front[:, [0, 2, 1]]]))


def _uv_rect(u0, v0, u1, v1, n):
    return np.repeat(np.array([[[u0, v1], [u1, v1], [u1, v0], [u0, v0]]], float), n, axis=0)


def _tree3d_arrays(trees, sel, seed=0):
    """(foliage arrays, bark arrays) for 3D trees: conifers from drooping branch cards in whorls
    around the trunk, broadleaves from leaf-cluster cards spread over an ellipsoid crown. Normals
    point out of the crown, so it is lit like a volume."""
    rng = np.random.default_rng(seed)
    p, h, yaw, kind = trees.pos[sel], trees.height[sel], trees.yaw[sel], trees.kind[sel]
    clear = trees.clear[sel] if trees.clear is not None else np.full(len(p), np.inf)
    away = trees.away[sel] if trees.away is not None else np.zeros((len(p), 2))
    # clearance counts from the road surface, not the tree base (a road on an embankment beside
    # the tree had a crown lying on it)
    rise = trees.road_z[sel] - p[:, 2] if trees.road_z is not None else np.zeros(len(p))
    rise = np.where(np.isnan(rise), 0.0, np.maximum(rise, 0.0))
    up = np.array([0.0, 0.0, 1.0])

    def reach_cap(dxy, low, ids):
        """Longest reach along dxy that keeps a branch below CLEARANCE off the carriageway
        (0.4 m short of the edge); inf where the branch points away or is high enough."""
        toward = -(dxy[:, 0] * away[ids, 0] + dxy[:, 1] * away[ids, 1])
        cap = np.where(toward > 0.05, (clear[ids] - 0.4) / np.maximum(toward, 0.05), np.inf)
        return np.where(low, np.maximum(cap, 0.25), np.inf)
    leaf, bark = _Cards(), _Cards()
    # Trunks: two crossed quads.
    for a in (yaw, yaw + np.pi / 2):
        d = np.column_stack([np.cos(a), np.sin(a), np.zeros_like(a)])
        top = np.where(kind == 0, 0.92, 0.62) * h
        r0 = np.where(kind == 0, 0.016, 0.022) * h + 0.06
        c = np.stack([p - d * r0[:, None], p + d * r0[:, None], p + d * (0.3 * r0)[:, None] + up * top[:, None],
                      p - d * (0.3 * r0)[:, None] + up * top[:, None]], 1)
        c[:, :2, 2] -= 0.3
        nrm = np.cross(d, up)
        bark.add(c, nrm, _uv_rect(0, 0, 1, 4, len(p)))
    con, brd = np.where(kind == 0)[0], np.where(kind == 1)[0]
    if len(con):
        P, H, Y = p[con], h[con], yaw[con]
        R = CROWN[0] * H * rng.uniform(0.9, 1.1, len(con))
        layers, per = 10, 6
        base = 0.18 * H
        var = rng.integers(0, 2, len(con))
        for j in range(layers):
            f = j / layers
            y = base + (0.93 * H - base) * f ** 0.85
            r = R * (1 - f) ** 0.95 + 0.04 * H
            for k in range(per):
                a = Y + j * 0.83 + k * 2 * np.pi / per + rng.normal(0, 0.18, len(con))
                d = np.column_stack([np.cos(a), np.sin(a), np.zeros_like(a)])
                # A bough is bent: the inner half leaves the trunk almost level, the outer half
                # droops (spruce). Each half is rolled a little, alternating, so the crown is
                # covered from the side too without big flat planes.
                roll = (0.45 if (j + k) % 2 else -0.45) + rng.normal(0, 0.12, len(con))
                s = (np.column_stack([-np.sin(a), np.cos(a), np.zeros_like(a)]) * np.cos(roll)[:, None]
                     + up * np.sin(roll)[:, None])
                lr = r * rng.uniform(0.85, 1.1, len(con))
                lr = np.minimum(lr, reach_cap(d, y - 0.42 * lr < trees_mod.CLEARANCE + rise[con], con))
                inner = P + up * y[:, None]
                mid = P + d * (0.5 * lr)[:, None] + up * (y - 0.06 * lr)[:, None]
                outer = P + d * lr[:, None] + up * (y - 0.42 * lr)[:, None]
                wi, wm, wo = (0.10 * lr)[:, None], (0.30 * lr)[:, None], (0.36 * lr)[:, None]
                v0 = var * 0.5
                for (pa, wa, ua), (pb, wb, ub) in (((inner, wi, 0.0), (mid, wm, 0.25)),
                                                   ((mid, wm, 0.25), (outer, wo, 0.5))):
                    c = np.stack([pa - s * wa, pb - s * wb, pb + s * wb, pa + s * wa], 1)
                    droop = (pb - pa)[:, 2:3] / np.maximum(np.linalg.norm(pb - pa, axis=1, keepdims=True), 1e-6)
                    nrm = d * (0.45 - droop) + up * 0.85
                    uv = np.stack([np.column_stack([np.full_like(v0, ua), v0 + 0.5]),
                                   np.column_stack([np.full_like(v0, ub), v0 + 0.5]),
                                   np.column_stack([np.full_like(v0, ub), v0]),
                                   np.column_stack([np.full_like(v0, ua), v0])], 1)
                    leaf.add(c, nrm, uv)
        # Tip: two small crossed vertical cards (branch texture pointing up).
        for a in (Y, Y + np.pi / 2):
            s = np.column_stack([np.cos(a), np.sin(a), np.zeros_like(a)])
            lo, hi = P + up * (0.80 * H)[:, None], P + up * (1.02 * H)[:, None]
            w = (0.07 * H)[:, None]
            c = np.stack([lo - s * w, lo + s * w, hi + s * w * 0.15, hi - s * w * 0.15], 1)
            uv = np.repeat(np.array([[[0.0, 0.5], [0.0, 0.0], [0.5, 0.0], [0.5, 0.5]]]), len(con), 0)
            leaf.add(c, np.repeat(up[None], len(con), 0) + np.cross(s, up) * 0.3, uv)
    if len(brd):
        P, H, Y = p[brd], h[brd], yaw[brd]
        rx = CROWN[1] * H * rng.uniform(0.85, 1.1, len(brd))
        rz = 0.30 * H
        ctr = P + up * (0.63 * H)[:, None]
        k = np.arange(16) + 0.5   # Fibonacci sphere: evenly spread cluster directions
        el = np.arcsin(1 - 2 * k / 16)
        az = k * np.pi * (3 - np.sqrt(5))
        for e_, a_ in zip(el, az):
            a = Y + a_
            dirs = np.column_stack([np.cos(e_) * np.cos(a), np.cos(e_) * np.sin(a), np.full_like(a, np.sin(e_))])
            off = dirs * np.column_stack([rx, rx, rz]) * 0.72
            sz0 = 0.62 * rx
            # Clusters low over a road are pulled back towards the trunk (and made smaller).
            horiz = np.linalg.norm(off[:, :2], axis=1)
            dxy = off[:, :2] / np.maximum(horiz, 1e-6)[:, None]
            low = ctr[:, 2] - P[:, 2] + off[:, 2] - 0.7 * sz0 < trees_mod.CLEARANCE + rise[brd]
            cap = reach_cap(dxy, low, brd)
            f = np.clip(cap / np.maximum(horiz + sz0, 1e-6), 0.3, 1.0)
            off[:, :2] *= f[:, None]
            centre = ctr + off
            # card spans the tangent plane of the crown at that point
            t1 = np.cross(dirs, up)
            t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-6)
            t2 = np.cross(t1, dirs)
            roll = rng.uniform(0, 2 * np.pi, len(brd))
            t1, t2 = (t1 * np.cos(roll)[:, None] + t2 * np.sin(roll)[:, None],
                      -t1 * np.sin(roll)[:, None] + t2 * np.cos(roll)[:, None])
            sz = (sz0 * f)[:, None]
            c = np.stack([centre - t1 * sz - t2 * sz, centre + t1 * sz - t2 * sz,
                          centre + t1 * sz + t2 * sz, centre - t1 * sz + t2 * sz], 1)
            cell = rng.integers(0, 4, len(brd))
            u0, v0 = 0.5 + (cell % 2) * 0.25, (cell // 2) * 0.5
            uv = np.stack([np.column_stack([u0, v0 + 0.5]), np.column_stack([u0 + 0.25, v0 + 0.5]),
                           np.column_stack([u0 + 0.25, v0]), np.column_stack([u0, v0])], 1)
            leaf.add(c, dirs + up * 0.25, uv)
    return leaf.arrays(), bark.arrays()


DETAIL_CELL = 128.0                                  # m: facade details per mesh
DETAIL_NEAR = 170.0
DETAIL_FAR = ((DETAIL_NEAR, 365.0), (350.0, 750.0))  # m from the mesh in which the far panes show
DETAIL_OFF = (0.18, 0.55)                            # m they stand further out
FAR_PANES = ("irl_d_window", "irl_d_shutter", "irl_d_door")


def _cells(mesh, size):
    """{(cx, cy): Mesh} of the triangles by the cell of their middle."""
    out = {}
    for mat, part in mesh.parts.items():
        if not part.indices:
            continue
        P, N, U = (np.asarray(v, float) for v in (part.positions, part.normals, part.uvs))
        I = np.asarray(part.indices, np.int64).reshape(-1, 3)
        key = np.floor(P[I][:, :, :2].mean(axis=1) / size).astype(int)
        cells, inv = np.unique(key, axis=0, return_inverse=True)
        for k, c in enumerate(cells):
            used, back = np.unique(I[inv.ravel() == k], return_inverse=True)
            q = out.setdefault((int(c[0]), int(c[1])), Mesh()).part(mat)
            q.positions, q.normals, q.uvs = P[used].tolist(), N[used].tolist(), U[used].tolist()
            q.indices = back.reshape(-1, 3).tolist()
    return out


def _far_panes(detail, off):
    """Windows, shutters and doors of a facade mesh moved out of the wall by off."""
    out = Mesh()
    for mat in FAR_PANES:
        part = detail.parts.get(mat)
        if part is not None and part.indices:
            q = out.part(mat)
            q.positions = (np.asarray(part.positions, float) + np.asarray(part.normals, float) * off).tolist()
            q.normals, q.uvs, q.indices = part.normals, part.uvs, part.indices
    return out


def _objects_kn5(scene, path, log):
    w = kn5.Writer()
    ids = _building_materials(w)
    bgroup = kn5.Node("buildings", 1, np.eye(4, dtype=np.float32))
    w.root.children.append(bgroup)
    # Building tiles are merged into blocks of BLOCK x BLOCK tiles: one mesh per material and block
    # instead of per 128 m tile (about 3000 draw calls in view before, too many for VR).
    blocks: dict = {}
    for (kx, ky), (mesh, (ox, oy)) in sorted(scene.building_chunks.items()):
        blocks.setdefault((kx // BLOCK, ky // BLOCK), []).append((mesh, (ox, oy)))
    for (bx, by), members in sorted(blocks.items()):
        # Facade details (windows, shutters, balconies ...) have no collision and a shorter range.
        body, detail = Mesh(), Mesh()
        for mesh, (ox, oy) in members:
            for mat, part in mesh.parts.items():
                one = Mesh()
                one.parts[mat] = part
                (detail if mat.startswith("irl_d_") else body).extend(one, offset=(ox, oy, 0.0))
        bgroup.children += _mesh_nodes(w, body, f"1WALL_b{bx}_{by}", ids, lod_out=2500.0)
        # (the depth buffer cannot tell a window from the wall 7 cm behind it from about 200 m on: whole facades
        #  flickered. Far away a plain copy of the panes stands well in front of the wall instead)
        for (cx, cy), one in _cells(detail, DETAIL_CELL).items():
            bgroup.children += _mesh_nodes(w, one, f"bdet{cx}_{cy}", ids, lod_out=DETAIL_NEAR + 15.0)
            for k, (lod_in, lod_out) in enumerate(DETAIL_FAR):
                bgroup.children += _mesh_nodes(w, _far_panes(one, DETAIL_OFF[k]), f"bfar{k}_{cx}_{cy}", ids,
                                               lod_in=lod_in, lod_out=lod_out, cast_shadows=False)
        # the same faces from behind: nothing is see-through (scene/solid.py)
        bgroup.children += _mesh_nodes(w, solid.backs(body, also=[detail]), f"inside{bx}_{by}", ids, lod_out=600.0, cast_shadows=False)
        bgroup.children += _mesh_nodes(w, solid.backs(detail, solid.DETAIL, also=[body]), f"insided{bx}_{by}", ids, lod_out=120.0,
                                       cast_shadows=False)
    if scene.bridges is not None and not scene.bridges.is_empty():
        bgroup.children += _mesh_nodes(w, scene.bridges, "1WALL_bridge", ids, lod_out=3000.0)
        bgroup.children += _mesh_nodes(w, solid.backs(scene.bridges), "insideb", ids, lod_out=600.0, cast_shadows=False)
    if scene.roadside is not None and not scene.roadside.is_empty():
        _roadside_materials(w, ids)
        prefix = {"rs_verge": ("1GROUND_verge", 900.0), "rs_rail": ("1WALL_rail", 900.0),
                  "rs_metal": ("rsmetal", 400.0), "rs_post": ("rspost", 400.0), "rs_reflector": ("rsrefl", 400.0),
                  "rs_reflector_amber": ("rsrefla", 400.0), "rs_paint": ("rspaint", 400.0),
                  "rs_island": ("1ROAD_island", 900.0), "rs_rock": ("rsrock", 450.0),
                  "sw_curb": ("1ROAD_curb", 700.0), "sw_walk": ("1ROAD_walk", 700.0),
                  "rl_ballast": ("1GRAVEL_ballast", 1500.0), "rl_slope": ("1GRAVEL_bslope", 1500.0),
                  "rl_steel": ("rlsteel", 500.0), "rl_head": ("rlhead", 700.0), "rl_tram": ("rltram", 700.0),
                  "bw_wall": ("1WALL_bwwall", 600.0), "bw_hedge": ("1WALL_bwhedge", 700.0),
                  "bw_fence": ("bwfence", 250.0), "bw_glass": ("bwglass", 400.0), "bw_hydrant": ("bwhyd", 250.0),
                  "irl_concrete": ("1WALL_bwslab", 500.0), "irl_d_wood": ("bwbench", 250.0),
                  "fs_canopy": ("fscanopy", 900.0), "fs_pump": ("1WALL_fspump", 400.0),
                  "fs_light": ("fslight", 500.0), "cat_mast": ("1WALL_catmast", 700.0), "cat_wire": ("catwire", 260.0),
                  "rw_body": ("1WALL_rwbody", 1100.0), "rw_dark": ("1WALL_rwbogie", 500.0)}
        for mat, part in scene.roadside.parts.items():
            one = Mesh()
            one.parts[mat] = part
            name, lod = prefix[mat]
            bgroup.children += _mesh_nodes(w, one, name, ids, lod_out=lod)
            if mat in solid.ROADSIDE:
                bgroup.children += _mesh_nodes(w, solid.backs(one), "insider", ids, lod_out=min(lod, 500.0), cast_shadows=False)

    wm = getattr(scene, "water", None)
    if wm is not None and not wm.is_empty():
        # Custom Shaders Patch replaces the shader ([Material_Water] in ext_config); without CSP this
        # plain dark, glossy surface is what shows
        w.texture("irl_water.dds", dds.encode_dxt1(Image.new("RGB", (8, 8), (38, 58, 62))))
        w.texture("irl_water_nm.dds", dds.encode_dxt1(Image.new("RGB", (8, 8), (128, 128, 255))))
        ids["irl_water"] = w.material(_mat("irl_water", "ksPerPixelNM",
                                           {"txDiffuse": "irl_water.dds", "txNormal": "irl_water_nm.dds"},
                                           ksAmbient=0.25, ksDiffuse=0.2, ksSpecular=0.6, ksSpecularEXP=80.0))
        bgroup.children += _mesh_nodes(w, wm, "water", ids, lod_out=4000.0)

    sg = getattr(scene, "signage", None)
    if sg is not None and not sg.is_empty():
        if scene.roadside is None or scene.roadside.is_empty():
            _roadside_materials(w, ids)
        _signage_materials(w, ids, scene)
        for mat, part in sg.parts.items():
            one = Mesh()
            one.parts[mat] = part
            if mat.startswith("tl_"):
                name, lod = "tl" + mat[3:].replace("_", ""), 600.0
            else:
                name, lod = SIGNAGE_NAMES.get(mat, ("rsx", 500.0))
            bgroup.children += _mesh_nodes(w, one, name, ids, lod_out=lod)

    tgroup = kn5.Node("trees", 1, np.eye(4, dtype=np.float32))
    w.root.children.append(tgroup)
    ts = scene.trees
    if ts is not None and len(ts.pos):
        w.texture("tree_conifer.dds", dds.encode_bgra(treetex.atlas(0), alpha_ref=128))
        w.texture("tree_broadleaf.dds", dds.encode_bgra(treetex.atlas(1), alpha_ref=128))
        tid = {}
        for kind, t in ((0, "tree_conifer"), (1, "tree_broadleaf")):
            tid[kind] = w.material(_mat(t, "ksPerPixelAT", {"txDiffuse": t + ".dds"}, alpha_tested=True,
                                        ksAmbient=0.38, ksDiffuse=0.24, ksAlphaRef=0.5))
        w.texture("tree_cards.dds", dds.encode_bgra(treetex.card_atlas(), alpha_ref=128))
        w.texture("tree_bark.dds", dds.encode_dxt1(treetex.bark_texture()))
        tid["cards"] = w.material(_mat("tree_cards", "ksPerPixelAT", {"txDiffuse": "tree_cards.dds"},
                                       alpha_tested=True, ksAmbient=0.40, ksDiffuse=0.26, ksAlphaRef=0.5))
        tid["bark"] = w.material(_mat("tree_bark", "ksPerPixel", {"txDiffuse": "tree_bark.dds"},
                                      ksAmbient=0.27, ksDiffuse=0.26))
        if scene.route is not None and len(scene.route) >= 2:
            near = _near_route(ts.pos, scene.route, TREE3D_REACH)
        else:   # area track: every street is driven, so the trees along all of them are 3D
            near = ts.clear < TREE3D_AREA_EDGE if ts.clear is not None else np.zeros(len(ts.pos), bool)
        keys = np.floor(ts.pos[:, :2] / (TILE * BLOCK)).astype(int)     # (blocks, as the buildings)
        meshes = []    # (name, pos, nrm, uv, idx, material, lod_in, lod_out, foliage)
        for key in sorted(set(map(tuple, keys))):
            here = np.all(keys == key, axis=1)
            for kind in (0, 1):
                # Billboards everywhere; near the route only from TREE3D_RANGE on (3D trees closer).
                for lod_in, sub in ((0.0, here & (ts.kind == kind) & ~near), (TREE3D_RANGE, here & (ts.kind == kind) & near)):
                    sel = np.where(sub)[0]
                    for s in range(0, len(sel), TREES_PER_MESH):
                        pos, nrm, uv, idx = _tree_arrays(ts, sel[s:s + TREES_PER_MESH], seed=hash((key, kind, s)) & 0xFFFF)
                        meshes.append((f"trees_{key[0]}_{key[1]}_{kind}_{s}_{int(lod_in)}", pos, nrm, uv, idx,
                                       tid[kind], lod_in, 1800.0, True))
            sel = np.where(here & near)[0]
            for s in range(0, len(sel), TREES3D_PER_MESH):
                part = sel[s:s + TREES3D_PER_MESH]
                (lp, ln_, lu, li), (bp, bn, bu, bi) = _tree3d_arrays(ts, part, seed=hash((key, s, 3)) & 0xFFFF)
                meshes.append((f"tree3d_{key[0]}_{key[1]}_{s}", lp, ln_, lu, li, tid["cards"], 0.0, TREE3D_RANGE, True))
                meshes.append((f"trunk3d_{key[0]}_{key[1]}_{s}", bp, bn, bu, bi, tid["bark"], 0.0, TREE3D_RANGE, False))
        # Hard rule on the finished cards: no leaf in the driving space of any carriageway or bridge.
        leaves = [m for m in meshes if m[8]]
        if leaves:
            allpos = trees_mod.clear_foliage(np.concatenate([m[1] for m in leaves]), scene.roads,
                                             roads_mod.SegmentIndex(scene.roads, bridges=True), log)
            if getattr(scene, "lines", None):
                from ..scene.smooth import lift_leaves
                allpos = lift_leaves(allpos, scene.lines)
            cuts = np.cumsum([len(m[1]) for m in leaves])[:-1]
            fixed = dict(zip((m[0] for m in leaves), np.split(allpos, cuts)))
        for name, pos, nrm, uv, idx, mat, lod_in, lod_out, foliage in meshes:
            pos = fixed[name] if foliage else pos
            tgroup.children.append(kn5.mesh_node(name, to_ac(pos), to_ac(nrm), uv, idx, mat,
                                                 lod_in=lod_in, lod_out=lod_out, cast_shadows=True))
        log(f"Trees: {int(near.sum())} as real 3D trees near the {'route' if scene.route is not None else 'streets'}, "
            "the rest as billboards")
    w.write(path)
    log(f"Objects: {len(scene.building_chunks)} building tiles, {0 if ts is None else len(ts.pos)} trees")


# -- metadata ----------------------------------------------------------------------
def _bounds_wgs84(region):
    x0, y0, x1, y1 = region.bounds
    lat, lon = region.frame.to_wgs84(np.array([x0, x1, x1, x0]), np.array([y0, y0, y1, y1]))
    return [[round(float(lo), 6), round(float(la), 6)] for la, lo in zip(lat, lon)]



def _map_files(scene, track_dir):
    """map.png (roads, white on transparent) and data/map.ini for the in-game minimap."""
    pts = np.concatenate([r.pts for r in scene.roads]) if scene.roads else np.zeros((1, 2))
    ac = to_ac(np.column_stack([pts, np.zeros(len(pts))]))
    xmin, zmin = ac[:, 0].min() - 30, ac[:, 2].min() - 30
    xmax, zmax = ac[:, 0].max() + 30, ac[:, 2].max() + 30
    scale = max((xmax - xmin), (zmax - zmin)) / 1600.0
    W, H = int((xmax - xmin) / scale) + 1, int((zmax - zmin) / scale) + 1
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for r in sorted(scene.roads, key=lambda r: r.rank):
        a = to_ac(np.column_stack([r.pts[::4], np.zeros(len(r.pts[::4]))]))
        xy = [((x - xmin) / scale, (z - zmin) / scale) for x, _, z in a]
        if len(xy) > 1:
            on = r.on_route or scene.route is None
            d.line(xy, fill=(255, 255, 255, 255 if on else 110), width=max(2, int(r.width / scale * (1.6 if on else 1))))
    img.save(track_dir / "map.png")
    (track_dir / "data" / "map.ini").write_text(
        f"[PARAMETERS]\nWIDTH={W * scale:.3f}\nHEIGHT={H * scale:.3f}\nMARGIN=0\nSCALE_FACTOR={scale:.5f}\n"
        f"MAX_SIZE=1600\nX_OFFSET={-xmin:.3f}\nZ_OFFSET={-zmin:.3f}\nDRAWING_SIZE=10\n", encoding="utf-8")
    outline = img.resize((max(1, W * 512 // max(W, H)), max(1, H * 512 // max(W, H))), Image.LANCZOS)
    return outline


# Custom Shaders Patch settings shipped with every track: 3D grass on the meadows of the aerial
# image (green, mid-dark texels of the terrain tiles), never on roads, buildings or under trees.
EXT_CONFIG = """[ABOUT]
AUTHOR = irlmap

[GRASS_FX]
GRASS_MATERIALS = t_?
GRASS_MESHES = 1GROUND_?
OCCLUDING_MATERIALS = road_?, irl_?, pave_?, sw_?, rs_?
ORIGINAL_GRASS_MATERIALS =
MASK_MAIN_THRESHOLD = 0.22
MASK_RED_THRESHOLD = 0.12
MASK_MIN_LUMINANCE = 0.03
MASK_MAX_LUMINANCE = 0.6
MASK_BLUR = 2
SHAPE_SIZE = 1.5
SHAPE_TIDY = 0.0
SHAPE_CUT = 0.0
SHAPE_WIDTH = 1.0

[INCLUDE: common/conditions.ini]
[INCLUDE: common/materials_track.ini]

; -- rivers and lakes: CSP water shader (reflections, waves) on the water surface --
[Material_Water]
Materials = irl_water
Type = LAKE
UseRecommendedTextures = 1
UnevenWaterFix = 1

; -- night: street lamps and tunnel lamps light the road (Custom Shaders Patch) --
[MATERIAL_ADJUSTMENT_0]
ACTIVE = 1
DESCRIPTION = street lamp heads glow at night
MATERIALS = rs_lamp
KEY_0 = ksEmissive
VALUE_0 = 40, 36, 28
VALUE_0_OFF = 0.3, 0.3, 0.28
CONDITION = NIGHT_SMOOTH

[LIGHT_SERIES_0]
ACTIVE = 1
DESCRIPTION = street lamps (one light per lamp head)
MATERIALS = rs_lamp
CLUSTER_THRESHOLD = 3
OFFSET = 0, -0.25, 0
DIRECTION = 0, -1, 0
SPOT = 150
SPOT_SHARPNESS = 0.25
RANGE = 26
RANGE_GRADIENT_OFFSET = 0.2
COLOR = 1, 0.86, 0.66, 12
SPECULAR_MULT = 0.6
FADE_AT = 450
FADE_SMOOTH = 80
CONDITION = NIGHT_SMOOTH

[LIGHT_SERIES_1]
ACTIVE = 1
DESCRIPTION = tunnel lamps (always on)
MATERIALS = irl_tunnel_lamp
CLUSTER_THRESHOLD = 6
OFFSET = 0, -0.2, 0
DIRECTION = 0, -1, 0
SPOT = 170
SPOT_SHARPNESS = 0.1
RANGE = 16
COLOR = 1, 0.93, 0.8, 6
SPECULAR_MULT = 0.5
FADE_AT = 300
FADE_SMOOTH = 60

; -- rain: wet asphalt with puddles, slippery paint, dark soaked ground --
[RAIN_FX]
PUDDLES_MATERIALS = road_?, pave_asphalt
SOAKING_MATERIALS = road_?, pave_?, sw_?, rs_island, irl_roof_?, irl_concrete, irl_plinth
LINES_MATERIALS = rs_paint, rs_paint_yellow
LINES_FILTER_MATERIALS = road_2way?, road_ow?
ROUGH_MATERIALS = t_?, far_?, near_?, rs_verge, rs_island_lawn, rs_rock, tree_?, irl_wall_?
SMOOTH_MATERIALS = rs_sign, rs_places, rs_metal, rs_tl_body, tl_?, irl_d_railing
"""


def road_point(roads, p):
    """(x, y, z) of the carriageway centre nearest to the local point p."""
    best, out = np.inf, None
    for r in roads:
        if r.z is None:
            continue
        d = np.hypot(r.pts[:, 0] - p[0], r.pts[:, 1] - p[1])
        k = int(np.argmin(d))
        if d[k] < best:
            best, out = d[k], (float(r.pts[k, 0]), float(r.pts[k, 1]), float(r.z[k]))
    return out


def _road_json(scene):
    """Route centreline in AC coordinates (data/irlmap_road.json, see course.py)."""
    laps = getattr(scene, "laps", None)
    line = laps[0].xy if laps else scene.route
    if line is None or len(line) < 2:
        return None
    pts = [(r.pts, r.z, getattr(r, "hw", 3.0)) for r in (laps[0].roads if laps else scene.roads)
           if r.z is not None and len(r.pts)]
    if not pts:
        return None
    allxy = np.concatenate([p for p, _, _ in pts])
    allz = np.concatenate([z for _, z, _ in pts])
    allhw = np.concatenate([np.full(len(p), hw) for p, _, hw in pts])
    near = {}

    def nearest(xy):
        key = xy.tobytes()
        if key not in near:
            out = np.empty(len(xy), dtype=np.int64)
            for a in range(0, len(xy), 256):      # nearest road point, in chunks (memory)
                q = xy[a:a + 256]
                d = (allxy[None, :, 0] - q[:, None, 0]) ** 2 + (allxy[None, :, 1] - q[:, None, 1]) ** 2
                out[a:a + 256] = np.argmin(d, axis=1)
            near[key] = out
        return near[key]
    out = course_mod.road_data(scene.region.frame, line, lambda xy: allz[nearest(xy)],
                               lambda xy: allhw[nearest(xy)]) or None
    if out and laps:
        out["loop"] = True
    return out


def _course(scene):
    """Start and finish for the in-game timer (AC coordinates), road tracks only."""
    if scene.route is None or not len(scene.route):
        return None
    sp = scene.spawn
    fin = road_point(scene.roads, scene.route[-1])
    if fin is None:
        return None
    start, finish = to_ac(np.array([[sp.x, sp.y, sp.z]]))[0], to_ac(np.array([fin]))[0]
    return {"start": [round(float(v), 2) for v in start], "finish": [round(float(v), 2) for v in finish],
            "length": round(float(scene.route_length), 1)}


def export(scene, track_dir: Path, progress=None, log=print) -> Path:
    track_dir = Path(track_dir)
    if track_dir.exists():
        shutil.rmtree(track_dir)
    (track_dir / "data").mkdir(parents=True)
    (track_dir / "ui").mkdir()
    tid = track_dir.name

    _main_kn5(scene, track_dir / f"{tid}.kn5", log)
    if progress:
        progress(0.05)
    _terrain_kn5(scene, track_dir / "terrain.kn5", lambda a, b: progress and progress(0.05 + 0.75 * a / b), log)
    _objects_kn5(scene, track_dir / "objects.kn5", log)
    if progress:
        progress(0.9)
    models = "".join(f"[MODEL_{i}]\nFILE={f}\nPOSITION=0,0,0\nROTATION=0,0,0\n\n"
                     for i, f in enumerate([f"{tid}.kn5", "terrain.kn5", "objects.kn5"]))
    (track_dir / "models.ini").write_text(models, encoding="utf-8")
    (track_dir / "data" / "surfaces.ini").write_text(SURFACES, encoding="utf-8")
    (track_dir / "extension").mkdir()
    (track_dir / "extension" / "ext_config.ini").write_text(EXT_CONFIG, encoding="utf-8")
    road = _road_json(scene)
    course = None
    if road:   # route centreline for start/finish picked later in the launcher; course = whole route
        (track_dir / "data" / "irlmap_road.json").write_text(json.dumps(road), encoding="utf-8")
        if getattr(scene, "net", None):
            (track_dir / "data" / "irlmap_net.json").write_text(json.dumps(scene.net, separators=(",", ":")), encoding="utf-8")
        course = course_mod.default_course(road)      # start line a few metres in front of the spawn
    course = course or _course(scene)
    if course:
        (track_dir / "data" / "irlmap_course.json").write_text(json.dumps(course), encoding="utf-8")
    pumps = getattr(scene, "pumps", None)
    if pumps:    # refuel spots for the HUD app (AC coordinates)
        ac_p = to_ac(np.asarray(pumps, dtype=np.float64))
        (track_dir / "data" / "irlmap_fuel.json").write_text(
            json.dumps({"pumps": [[round(float(v), 2) for v in p] for p in ac_p],
                        "bays": [{"p": [round(float(v), 2) for v in to_ac(np.array([b[:3]], float))[0]],
                                  "d": [round(float(b[3]), 4), round(-float(b[4]), 4)]}
                                 for b in getattr(scene, "fuel_bays", [])]}), encoding="utf-8")
    if getattr(scene, "traffic", None) and scene.traffic.get("junctions"):
        (track_dir / "data" / "irlmap_traffic.json").write_text(json.dumps(scene.traffic), encoding="utf-8")
    ai = getattr(scene, "ai", None) or ailine.build(scene.roads, scene.route)
    if ai:
        (track_dir / "ai").mkdir(exist_ok=True)
        (track_dir / "ai" / "fast_lane.ai").write_bytes(ai)
        course_mod.write_ideal(track_dir)
    lanes = getattr(scene, "lanes", None) or []
    for old in list((track_dir / "ai").glob("traffic_*.ai")) if (track_dir / "ai").exists() else []:
        old.unlink()
    lanes_json = track_dir / "data" / "irlmap_lanes.json"
    if lanes:      # (the traffic app drives the cars itself along these lanes: no .ai files needed)
        lanes_json.write_text(json.dumps({"version": 1, "lanes": [lane for _, _, lane in lanes]}), encoding="utf-8")
    elif lanes_json.exists():
        lanes_json.unlink()
    outline = _map_files(scene, track_dir)
    outline.save(track_dir / "ui" / "outline.png")
    if scene.preview is not None:
        scene.preview.save(track_dir / "ui" / "preview.png")
    lat, lon = scene.region.frame.center_wgs84
    length = scene.route_length or sum(len(r.pts) for r in scene.roads)
    ui = {"name": scene.title, "description": scene.description, "tags": ["irlmap", "real-world", "switzerland",
          "point to point" if scene.route is not None else "freeroam"],
          "geotags": [f"{lat:.5f}", f"{lon:.5f}"], "country": "Switzerland", "city": scene.title,
          "length": str(int(length)), "width": "7", "pitboxes": str(1 + len(getattr(scene, "slots", []) or [])),
          "run": "A-B" if scene.route is not None else "free roam", "author": "irlmap", "version": "1.0",
          "year": 2026}
    (track_dir / "ui" / "ui_track.json").write_text(json.dumps(ui, indent=2, ensure_ascii=False), encoding="utf-8")
    meta = {"title": scene.title, "mode": "route" if scene.route is not None else "area",
            "length_m": int(length), "area_km2": round(scene.region.area_km2, 2), "lat": lat, "lon": lon,
            "credits": scene.credits, "built": scene.built,
            "checks": getattr(scene, "checks", {}), "request": getattr(scene, "request", {}),
            "route": getattr(scene, "route_wgs84", []), "bounds": _bounds_wgs84(scene.region),
            "generator": GENERATOR, "app_version": VERSION}
    if getattr(scene, "laps", None):
        meta["lap_m"] = int(round(scene.laps[0].length))
    (track_dir / "irlmap.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    size = sum(p.stat().st_size for p in track_dir.rglob("*") if p.is_file())
    log(f"Track installed: {track_dir} ({size / 1e6:.0f} MB)")
    return track_dir
