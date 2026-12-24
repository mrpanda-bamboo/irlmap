"""Open slots between bridge decks of a built track: py tools/deck_gaps.py <track> [min_area=0.5] [image.png x0 y0 x1 y1]

Rasters (0.2 m) every horizontal surface of the bridges (road ribbons more than 2.5 m above the terrain, footways,
concrete slabs, tram decks) and closes the picture by CLOSE m: what the closing fills are slots between deck pieces
at one height through which the sky or the street below shows. Then the same picture from below: a ribbon is
visible from above only, so deck without a slab face looking down under it is a hole for whoever drives there."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from irlmap import ac  # noqa: E402
from irlmap.export import kn5  # noqa: E402

CELL, CLOSE = 0.2, 3.0


def triangles(track):
    """(n, 3, 3) local coordinates + kind (0 other, 1 terrain) of all nearly horizontal triangles."""
    out, kinds = [], []
    for f in sorted((ac.tracks_dir() / track).glob("*.kn5")):
        _, mats, _, root = kn5.read(str(f))
        for nd, _ in kn5.walk(root):
            if nd.cls != 2 or nd.verts is None:
                continue
            n = nd.name
            ground = n.startswith("1GROUND_t_")
            if not (ground or n.startswith(("1ROAD_", "1WALL_bridge", "1WALL_tram", "rltram"))) or "paved" in n:
                continue
            p = np.array(nd.verts["pos"], float)
            t = np.column_stack([p[:, 0], -p[:, 2], p[:, 1]])[np.array(nd.indices).reshape(-1, 3)]
            nz = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            flat = np.abs(nz[:, 2]) > 0.8 * np.linalg.norm(nz, axis=1)
            out.append(t[flat])
            kinds.append(np.full(int(flat.sum()), int(ground)))
    return np.concatenate(out), np.concatenate(kinds)


def report(title, gap, x0, y0, min_area):
    # group on a 2 m grid
    ys, xs = np.nonzero(gap)
    cells = {}
    for x, y in zip(xs * CELL + x0, ys * CELL + y0):
        cells.setdefault((int(x // 4), int(y // 4)), []).append((x, y))
    seen, spots = set(), []
    for key in cells:
        if key in seen:
            continue
        todo, pts = [key], []
        seen.add(key)
        while todo:
            a = todo.pop()
            pts += cells[a]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    b = (a[0] + dx, a[1] + dy)
                    if b in cells and b not in seen:
                        seen.add(b)
                        todo.append(b)
        spots.append((len(pts) * CELL * CELL, np.mean(pts, axis=0), np.ptp(np.array(pts), axis=0)))
    spots = sorted((s for s in spots if s[0] >= float(min_area)), key=lambda s: -s[0])
    print(f"{gap.sum() * CELL * CELL:.0f} m2 {title}, {len(spots)} spots")
    for a, c_, e in spots[:14]:
        print(f"  {a:6.1f} m2 at ({c_[0]:.0f}, {c_[1]:.0f}) extent {e[0]:.0f} x {e[1]:.0f} m")


def main(track, min_area=0.5, image=None, *box):
    t, kind = triangles(track)
    g = t[kind == 1]
    gc = g.mean(axis=1)
    x0, y0 = t[:, :, :2].min(axis=(0, 1))
    low = np.full(((gc[:, :2].max(axis=0) - [x0, y0]) // 8 + 2).astype(int), np.inf)   # lowest terrain per 8 m cell
    np.minimum.at(low, tuple(((gc[:, :2] - [x0, y0]) // 8).astype(int).T), gc[:, 2])
    r = t[kind == 0]
    c = r.mean(axis=1)
    ij = np.clip(((c[:, :2] - [x0, y0]) // 8).astype(int), 0, np.array(low.shape) - 1)
    up = r[c[:, 2] > low[ij[:, 0], ij[:, 1]] + 2.5]
    W, H = np.ceil((t[:, :, :2].max(axis=(0, 1)) - [x0, y0]) / CELL).astype(int) + 1
    im = Image.new("L", (int(W), int(H)), 0)
    d = ImageDraw.Draw(im)
    for q in (up[:, :, :2] - [x0, y0]) / CELL:
        d.polygon([tuple(v) for v in q], fill=255)
    k = int(CLOSE / 2 / CELL) * 2 + 1
    small = np.asarray(im) > 0
    rows, cols = np.flatnonzero(small.any(axis=1)), np.flatnonzero(small.any(axis=0))
    nz = np.cross(up[:, 1] - up[:, 0], up[:, 2] - up[:, 0])[:, 2]
    top, under = (Image.new("L", im.size, 0) for _ in range(2))
    for q, z in zip((up[:, :, :2] - [x0, y0]) / CELL, nz):
        ImageDraw.Draw(top if z > 0 else under).polygon([tuple(v) for v in q], fill=255)
    near = np.asarray(under.filter(ImageFilter.MaxFilter(31))) > 0      # (3 m round a slab: real decks only)
    hole = Image.fromarray(((np.asarray(top) > 0) & (np.asarray(under) == 0) & near).astype(np.uint8) * 255)
    hole = np.asarray(hole.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))) > 0
    report("open from below (no underside)", hole, x0, y0, min_area)
    closed = im
    for _ in range(3):
        closed = closed.filter(ImageFilter.MaxFilter(k // 3 | 1))
    for _ in range(3):
        closed = closed.filter(ImageFilter.MinFilter(k // 3 | 1))
    gap = (np.asarray(closed) > 0) & ~small
    report("slots between decks", gap, x0, y0, min_area)
    print(f"decks {small.sum() * CELL * CELL:.0f} m2")
    if image:
        bx = [float(v) for v in box]
        a0, a1 = int((bx[0] - x0) / CELL), int((bx[2] - x0) / CELL)
        b0, b1 = int((bx[1] - y0) / CELL), int((bx[3] - y0) / CELL)
        pic = np.full((b1 - b0, a1 - a0, 3), 235, np.uint8)
        pic[small[b0:b1, a0:a1]] = (110, 130, 170)
        pic[gap[b0:b1, a0:a1]] = (230, 40, 40)
        pic[hole[b0:b1, a0:a1]] = (250, 170, 0)
        Image.fromarray(pic[::-1]).save(image)


if __name__ == "__main__":
    main(*sys.argv[1:])
