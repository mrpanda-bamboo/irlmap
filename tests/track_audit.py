"""Audit of a finished irlmap track folder (the in-game files, read only).

usage: python tests/track_audit.py <track folder> [--steps] [--all-kn5] [--json out.json]

Checks: data files (models/surfaces/map/ui), kn5 structure (16-bit limits, NaN, degenerate and
flipped triangles, physics prefixes, spawn dummies, float precision far from the origin), textures
(DDS sizes -> metres per pixel), the AI line (format, heights on the road, lateral position, speeds),
and with --steps the drivable surface step check of tools/surface_check.py on the road kn5."""
from __future__ import annotations

import configparser
import json
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from irlmap.export import kn5  # noqa: E402

PHYS = ("1ROAD_", "1GROUND_", "1GRAVEL_", "1WALL_", "1KERB_", "1SAND_")


def ini(p):
    cp = configparser.ConfigParser(strict=False, inline_comment_prefixes=(";",))
    cp.optionxform = str
    cp.read(p, encoding="utf-8")
    return cp


def dds_info(blob):
    if blob[:4] != b"DDS ":
        return None
    h, w = struct.unpack_from("<2I", blob, 12)
    mips = struct.unpack_from("<I", blob, 28)[0]
    four = blob[84:88]
    return w, h, mips, four.decode("ascii", "replace").strip("\0")


def audit_kn5(path, out, tex_data=False):
    ver, textures, mats, root = kn5.read(str(path), with_texture_data=tex_data)
    r = {"file": path.name, "mb": round(path.stat().st_size / 1e6, 1), "version": ver,
         "textures": len(textures), "materials": len(mats)}
    meshes = [n for n, _ in kn5.walk(root) if n.cls == 2]
    dummies = [n.name for n, _ in kn5.walk(root) if n.cls == 1 and n.name.startswith("AC_")]
    prefix = Counter(next((p for p in PHYS if n.name.startswith(p)), "visual") for n in meshes)
    nv = np.array([len(n.verts) for n in meshes]) if meshes else np.zeros(1)
    issues = Counter()
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    tri_total = 0
    per_mat_tris = Counter()
    for n in meshes:
        p = n.verts["pos"].astype(np.float64)
        idx = n.indices.astype(np.int64)
        if len(p) == 0 or len(idx) == 0:
            issues["empty mesh"] += 1
            continue
        if not np.isfinite(p).all():
            issues["NaN/inf vertex"] += 1
        if idx.max() >= len(p):
            issues["index out of range"] += 1
            continue
        if len(idx) % 3:
            issues["index count not multiple of 3"] += 1
            continue
        lo, hi = np.minimum(lo, p.min(0)), np.maximum(hi, p.max(0))
        t = idx.reshape(-1, 3)
        tri_total += len(t)
        per_mat_tris[mats[n.material].name if n.material < len(mats) else "?"] += len(t)
        a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
        fn = np.cross(b - a, c - a)
        area = 0.5 * np.linalg.norm(fn, axis=1)
        issues["degenerate triangles (<1 mm2)"] += int((area < 1e-6).sum())
        nrm = n.verts["nrm"].astype(np.float64)
        ln = np.linalg.norm(nrm, axis=1)
        issues["non-unit normals"] += int((np.abs(ln - 1) > 0.02).sum())
        if n.name.startswith(("1ROAD_", "1GRAVEL_")):
            vn = nrm[t[:, 0]]
            good = area > 1e-6
            issues["road triangles facing away from their normal"] += int(((fn * vn).sum(1)[good] < 0).sum())
            # drivable triangles facing down (car falls through)
            issues["road triangles facing down"] += int((fn[good, 1] < 0).sum() if (fn[good, 1] < 0).mean() < 0.5 else 0)
    r.update(meshes=len(meshes), dummies=dummies, prefixes=dict(prefix), triangles=tri_total,
             max_verts_per_mesh=int(nv.max()), meshes_over_60k=int((nv > 60000).sum()),
             bbox_ac=[[round(float(v), 1) for v in lo], [round(float(v), 1) for v in hi]],
             issues={k: v for k, v in issues.items() if v})
    far = float(np.max(np.abs(np.r_[lo[[0, 2]], hi[[0, 2]]]))) if np.isfinite(lo).all() else 0
    r["max_dist_from_origin_m"] = round(far, 0)
    r["float32_step_at_edge_mm"] = round(float(np.spacing(np.float32(far))) * 1000, 3)
    r["top_materials_by_tris"] = per_mat_tris.most_common(8)
    if tex_data:
        sizes = Counter()
        for name, blob in textures.items():
            info = dds_info(blob)
            if info:
                sizes[f"{info[0]}x{info[1]} {info[3]}"] += 1
        r["texture_sizes"] = sizes.most_common(10)
    out.append(r)
    return root, mats


def parse_ai(b):
    ver, n, _, _ = struct.unpack_from("<4i", b, 0)
    pts = np.frombuffer(b, dtype=[("p", "<f4", 3), ("s", "<f4"), ("i", "<i4")], count=n, offset=16)
    o = 16 + n * 20
    m = struct.unpack_from("<i", b, o)[0]
    extra = np.frombuffer(b, dtype="<f4", count=m * 18, offset=o + 4).reshape(m, 18)
    return ver, pts, extra, o + 4 + m * 72


def road_top(root, xs, zs):
    """Topmost drivable surface height (AC y) under AC points (x, z), sampled from road triangles."""
    from surface_check import MAX_GRADE  # noqa: F401
    best = np.full(len(xs), -np.inf)
    P = np.column_stack([xs, zs])
    for n, _ in kn5.walk(root):
        if n.cls != 2 or not n.name.startswith(("1ROAD_", "1GRAVEL_")) or n.name.startswith(("1ROAD_curb", "1ROAD_walk", "1ROAD_kerb")):
            continue
        p = n.verts["pos"].astype(np.float64)
        t = n.indices.astype(np.int64).reshape(-1, 3)
        lo, hi = p[:, [0, 2]].min(0), p[:, [0, 2]].max(0)
        sel = np.flatnonzero((P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0]) & (P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1]))
        if not len(sel):
            continue
        A, B, C = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
        tlo = np.minimum(np.minimum(A, B), C)[:, [0, 2]]
        thi = np.maximum(np.maximum(A, B), C)[:, [0, 2]]
        for k in sel:
            q = P[k]
            cand = np.flatnonzero((tlo[:, 0] <= q[0]) & (thi[:, 0] >= q[0]) & (tlo[:, 1] <= q[1]) & (thi[:, 1] >= q[1]))
            for c in cand:
                a, b, cc = A[c][[0, 2]], B[c][[0, 2]], C[c][[0, 2]]
                v0, v1, v2 = b - a, cc - a, q - a
                den = v0[0] * v1[1] - v1[0] * v0[1]
                if abs(den) < 1e-12:
                    continue
                u = (v2[0] * v1[1] - v1[0] * v2[1]) / den
                v = (v0[0] * v2[1] - v2[0] * v0[1]) / den
                if u >= -1e-6 and v >= -1e-6 and u + v <= 1 + 1e-6:
                    y = A[c][1] + u * (B[c][1] - A[c][1]) + v * (C[c][1] - A[c][1])
                    best[k] = max(best[k], y)
    return best


def audit_ai(track, root, out):
    f = track / "ai" / "fast_lane.ai"
    if not f.exists():
        out.append({"ai": "missing"})
        return
    b = f.read_bytes()
    ver, pts, extra, end = parse_ai(b)
    p = pts["p"].astype(float)
    v = extra[:, 0] * 3.6
    side_l, side_r = extra[:, 5], extra[:, 6]
    width = side_l + side_r
    offset = (side_r - side_l) / 2          # >0: line left of the centre, <0: right of the centre
    r = {"ai_version": ver, "points": len(pts), "parsed_to_end": end + 4 == len(b),
         "length_m": round(float(pts["s"][-1]), 1),
         "speed_kmh": {"max": round(float(v.max()), 0), "median": round(float(np.median(v)), 0),
                       "p10": round(float(np.percentile(v, 10)), 0)},
         "road_width_m": {"median": round(float(np.median(width)), 2), "p10": round(float(np.percentile(width, 10)), 2),
                          "p90": round(float(np.percentile(width, 90)), 2)},
         "line_offset_from_centre_m_median": round(float(np.median(-offset)), 2),
         "radius_min_m": round(float(extra[:, 4].min()), 1),
         "grade_max_pct": round(float(np.abs(extra[:, 17]).max() * 100), 1)}
    # heights against the road mesh
    sample = np.arange(0, len(p), max(1, len(p) // 400))
    top = road_top(root, p[sample, 0], p[sample, 2])
    ok = np.isfinite(top)
    dz = p[sample, 1][ok] - top[ok]
    r["ai_points_over_road_pct"] = round(100 * ok.mean(), 1)
    if ok.any():
        r["ai_minus_road_height_cm"] = {"median": round(float(np.median(dz)) * 100, 1),
                                        "max_abs": round(float(np.abs(dz).max()) * 100, 1)}
    course = track / "data" / "irlmap_course.json"
    if course.exists():
        c = json.loads(course.read_text())
        r["course_length_m"] = c.get("length")
        st = np.array(c["start"])
        r["ai_start_to_course_start_m"] = round(float(np.linalg.norm(p[0] - st)), 1)
    out.append(r)


def audit_files(track, out):
    r = {"track": track.name}
    m = ini(track / "models.ini")
    files = [m[s]["FILE"] for s in m.sections()]
    r["models"] = files
    r["models_missing"] = [f for f in files if not (track / f).exists()]
    s = ini(track / "data" / "surfaces.ini")
    r["surfaces"] = {s[k]["KEY"]: float(s[k]["FRICTION"]) for k in s.sections()}
    mp = ini(track / "data" / "map.ini")
    r["map_ini"] = dict(mp["PARAMETERS"]) if mp.has_section("PARAMETERS") else "missing"
    ui = track / "ui" / "ui_track.json"
    if ui.exists():
        u = json.loads(ui.read_text(encoding="utf-8-sig"))
        r["ui"] = {k: u.get(k) for k in ("name", "length", "width", "pitboxes", "run", "geotags")}
    else:
        r["ui"] = "missing ui_track.json"
    meta = json.loads((track / "irlmap.json").read_text(encoding="utf-8"))
    r["generator"], r["app_version"] = meta.get("generator"), meta.get("app_version")
    r["checks"] = meta.get("checks")
    out.append(r)


def steps(track, out):
    import surface_check as sc
    main = track / f"{track.name}.kn5"

    class One:
        def glob(self, pat):
            return [main]
    tris, ids, names = sc.drivable(One())
    lo, hi = tris[:, :, :2].min((0, 1)), tris[:, :, :2].max((0, 1))
    cen = tris[:, :, :2].mean(1)
    cells = sorted({(int(a), int(b)) for a, b in np.floor(cen / sc.CELL).astype(int)})
    pts = [p for c in cells for p in sc._raster((tris, ids), c)]
    spots = sc._group(pts, names)
    out.append({"drivable_triangles": len(tris), "step_spots": len(spots),
                ">=5cm": sum(s["max_cm"] >= 5 for s in spots), ">=10cm": sum(s["max_cm"] >= 10 for s in spots),
                "worst": spots[:12]})


def main():
    track = Path(sys.argv[1])
    out = []
    audit_files(track, out)
    root, mats = audit_kn5(track / f"{track.name}.kn5", out, tex_data=True)
    audit_ai(track, root, out)
    if "--steps" in sys.argv:
        steps(track, out)
    if "--all-kn5" in sys.argv:
        for f in ("terrain.kn5", "objects.kn5"):
            if (track / f).exists():
                audit_kn5(track / f, out, tex_data=True)
    txt = json.dumps(out, indent=1, default=str)
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
