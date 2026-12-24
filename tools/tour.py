"""Build a track and photograph it in Assetto Corsa for a section-by-section comparison.

usage:
  py tools/tour.py build <request.json>     build the track, then plan the photo spots
  py tools/tour.py shoot <track_id> [car]   start AC, take the photos, quit, restore race.ini
  py tools/tour.py sheet <track_id>         contact sheet: in-game photo next to the aerial image

Photo spots: every SPACING metres along the route a driver's-eye view looking ahead and a
chase view from above; extra spots can be added to <track>/irlmap_shots.json by hand.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from irlmap import ac  # noqa: E402

ac.QUIET = True   # minimised + muted (irlmap/quiet.py)
from irlmap.export.assetto import road_point, to_ac  # noqa: E402
from irlmap.geo import Frame, wgs84_to_lv95  # noqa: E402

SPACING = 600.0
ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "cache" / "shots"


AREA_SPACING = 220.0     # area tracks: spots along their main streets
AREA_SPOTS = 30


def _plan(scene):
    if scene.route is None or len(scene.route) < 2:
        return _plan_area(scene)
    return _plan_line(scene, np.asarray(scene.route)[:, :2], SPACING)


def _plan_area(scene):
    """Area tracks have no route: spots along their main streets, longest first, at least
    AREA_SPACING apart."""
    streets = sorted((r for r in scene.roads if r.z is not None and not r.bridge and not r.tunnel
                      and r.priority >= 4 and len(r.pts) > 60), key=lambda r: -len(r.pts))
    shots, taken = [], []
    for r in streets:
        for sh in _plan_line(scene, r.pts, AREA_SPACING, first=len(shots) // 2):
            p = np.array([sh["pos"][0], -sh["pos"][2]])
            if sh["name"].endswith("a_drive"):
                if any(np.hypot(*(p - q)) < AREA_SPACING * 0.8 for q in taken):
                    continue
                taken.append(p)
            elif not taken or np.hypot(*(np.array(taken[-1]) - p)) > 40:
                continue                     # (its drive spot was skipped)
            shots.append(sh)
            if len(shots) >= 2 * AREA_SPOTS:
                return _renumber(shots)
    return _renumber(shots)


def _renumber(shots):
    for k, sh in enumerate(shots):
        sh["name"] = f"{k // 2:02d}" + sh["name"][-7:]
    return shots


def _plan_line(scene, route, spacing, first=0):
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    shots = []
    for k, s in enumerate(np.arange(40.0, seg[-1] - 40, spacing), start=first):
        i = int(np.searchsorted(seg, s))
        j = int(np.searchsorted(seg, min(seg[-1], s + 35)))
        p = road_point(scene.roads, route[i])
        q = road_point(scene.roads, route[j])
        if p is None or q is None:
            continue
        p, q = np.array(p), np.array(q)
        d = q - p
        d2 = d[:2] / max(np.linalg.norm(d[:2]), 1e-6)
        right = np.array([d2[1], -d2[0]])
        lat, lon = scene.region.frame.to_wgs84(p[0], p[1])
        eye = p + np.r_[right * 1.6, 1.25]                     # driver's seat, right-hand traffic
        look = q + np.r_[right * 1.6, 0.6] - eye
        back = p - np.r_[d2 * 22, -9.0]                        # chase view from above
        look2 = p + np.r_[d2 * 30, 0] - back
        for name, e, lk, fov in ((f"{k:02d}a_drive", eye, look, 62), (f"{k:02d}b_above", back, look2, 70)):
            shots.append({"name": name, "pos": [round(float(v), 2) for v in to_ac(e[None])[0]],
                          "look": [round(float(v), 4) for v in to_ac(lk[None])[0]], "fov": fov,
                          "km": round(float(s) / 1000, 2), "lat": float(lat), "lon": float(lon),
                          "heading": float(np.degrees(np.arctan2(d2[0], d2[1])))})
    return shots


def build(req_file):
    from irlmap.pipeline import BuildRequest, build_track
    d = json.loads(Path(req_file).read_text(encoding="utf-8"))
    req = BuildRequest(d["title"], d["mode"], center=d.get("center"), size_m=d.get("size_m", 2048),
                       waypoints=d.get("waypoints", []), corridor_m=d.get("corridor_m", 250))
    t0 = time.time()
    track_dir, scene = build_track(req, ac.tracks_dir(), log=lambda m: print(m, flush=True))
    shots = _plan(scene)
    (track_dir / "irlmap_shots.json").write_text(json.dumps(shots, indent=1), encoding="utf-8")
    print(f"built {track_dir.name} in {time.time() - t0:.0f} s, {len(shots)} photo spots planned")


def shoot(track, car=None, timeout=900, only=None, tag="", weather="3_clear"):
    """only: shot name prefixes (e.g. ["03", "08"]); tag: photos go to a sub folder."""
    if ac.is_running():   # (the owner may be driving: a second AC fails with "Steam API has failed")
        raise SystemExit("Assetto Corsa is running: not starting a photo tour")
    d = ac.tracks_dir() / track
    shots = json.loads((d / "irlmap_shots.json").read_text(encoding="utf-8"))
    if only:
        shots = [s for s in shots if s["name"][:2] in only]
    out = SHOTS / track / tag if tag else SHOTS / track
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.*"):   # files one by one: OneDrive or a viewer may hold the folder itself
        try:
            f.unlink()
        except OSError:
            pass
    tour = {"out": str(out).replace("\\", "/"), "quit": True,
            "shots": [{k: s[k] for k in ("name", "pos", "look", "fov", "settle") if k in s} for s in shots]}
    (d / "irlmap_tour.json").write_text(json.dumps(tour), encoding="utf-8")
    cars = [c for c in ac.cars() if c.get("installed", True)]
    car = car or next((c["id"] for c in cars if c["id"] == "ks_mazda_mx5_nd"), cars[0]["id"])
    skin = next((c["skins"][0]["id"] for c in cars if c["id"] == car and c.get("skins")), "")
    cfg = ac.cfg_dir()
    backup = (cfg / "race.ini").read_bytes() if (cfg / "race.ini").exists() else None
    was_vr = ac.vr_mode()
    try:
        proc = ac.launch(track, car, skin, time_of_day_min=14 * 60, weather=weather, vr=False)   # screenshots: screen
        t0 = time.time()
        while not (out / "done.txt").exists() and time.time() - t0 < timeout:
            if proc.poll() is not None and time.time() - t0 > 30:
                break
            time.sleep(2)
        print(f"{len(list(out.glob('*.jpg')))} photos after {time.time() - t0:.0f} s")
        for _ in range(30):
            if proc.poll() is not None:
                break
            time.sleep(1)
        if proc.poll() is None:   # AC sometimes hangs after "CLEAN EXIT" and keeps the track files locked
            proc.kill()
    finally:
        (d / "irlmap_tour.json").unlink(missing_ok=True)
        if backup is not None:
            (cfg / "race.ini").write_bytes(backup)
        ac.set_vr(was_vr)


def sheet(track):
    from irlmap.sources import imagery
    from irlmap.geo import TILE
    d = ac.tracks_dir() / track
    meta = json.loads((d / "irlmap.json").read_text(encoding="utf-8"))
    e, n = wgs84_to_lv95(meta["lat"], meta["lon"])
    frame = Frame(round(float(e) / TILE) * TILE, round(float(n) / TILE) * TILE)
    shots = json.loads((d / "irlmap_shots.json").read_text(encoding="utf-8"))
    out = SHOTS / track
    pages = []
    for s in shots:
        if not s["name"].endswith("a_drive"):
            continue
        photos = [out / f"{s['name']}.jpg", out / f"{s['name'][:2]}b_above.jpg"]
        if not photos[0].exists():
            continue
        x, y = frame.to_local(s["lat"], s["lon"])
        i, j = int(x // TILE), int(y // TILE)
        aerial = Image.new("RGB", (3 * 256, 3 * 256))
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                try:
                    t = imagery.tile_image(frame, i + di, j + dj, 256, 27).convert("RGB")
                except Exception:
                    continue
                aerial.paste(t, ((di + 1) * 256, (1 - dj) * 256))
        px = ((x - (i - 1) * TILE) / TILE * 256, (3 - (y - (j - 1) * TILE) / TILE) * 256)
        dr = ImageDraw.Draw(aerial)
        h = np.radians(s["heading"])
        dr.ellipse((px[0] - 7, px[1] - 7, px[0] + 7, px[1] + 7), outline=(255, 59, 48), width=3)
        dr.line((px[0], px[1], px[0] + 40 * np.sin(h), px[1] - 40 * np.cos(h)), fill=(255, 59, 48), width=3)
        row = Image.new("RGB", (2 * 960 + 540, 540), (20, 20, 20))
        for k, p in enumerate(photos):
            if p.exists():
                row.paste(Image.open(p).convert("RGB").resize((960, 540)), (k * 960, 0))
        row.paste(aerial.resize((540, 540)), (1920, 0))
        ImageDraw.Draw(row).text((12, 10), f"km {s['km']:.1f}", fill=(255, 255, 255))
        pages.append(row)
    for k in range(0, len(pages), 4):
        page = Image.new("RGB", (pages[0].width, 540 * len(pages[k:k + 4])))
        for r, row in enumerate(pages[k:k + 4]):
            page.paste(row, (0, r * 540))
        path = out / f"sheet_{k // 4:02d}.jpg"
        page.save(path, quality=85)
        print(path)


if __name__ == "__main__":
    cmd, arg = sys.argv[1], sys.argv[2]
    {"build": build, "shoot": lambda a: shoot(a, sys.argv[3] if len(sys.argv) > 3 else None),
     "sheet": sheet}[cmd](arg)
