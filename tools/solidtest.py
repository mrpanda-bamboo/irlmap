"""Is every drivable surface solid in the game? Feels the finished track with rays from inside Assetto Corsa.

Points are taken from the kn5 files (every road, paving, footway and terrain mesh, only where the mesh is the
topmost surface of its level); in the game a Lua app casts a ray from 0.6 m above each point straight down
(physics.raycastTrack) and reports the height it hits. A mesh the physics does not know shows up as hits that lie
too low (what is under it) or no hit at all: the car would sink or fall through.

Then the car itself is put down on DROPS paved places (and at the given spots) for 1.6 s each: it must stand there.

usage: py tools/solidtest.py <track id> [points per mesh, default 40] [x,y ...]   (AC runs minimised and muted)
       x,y: also feel a dense patch (12 x 12 m) around these local coordinates and put the car down there
Result: cache/shots/solidtest/<track>.json and a summary per kind of mesh."""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from irlmap import ac  # noqa: E402
from on_road_check import TRACKS, _meshes  # noqa: E402

ac.QUIET = True
OUT = Path(__file__).resolve().parent.parent / "cache" / "shots" / "solidtest"
ABOVE, DEPTH, TOL = 0.6, 6.0, 0.03
DROPS = 100

LUA = r"""
local out = '%OUT%'
local pts, res, i, t, started = {}, {}, 1, 0, false
for x, y, z in io.load(out .. '/points.txt'):gmatch('(%S+) (%S+) (%S+)') do
  pts[#pts + 1] = vec3(tonumber(x), tonumber(y), tonumber(z))
end
local down = vec3(0, -1, 0)
local drops, di, dt0, dres = {}, 0, 0, {}
for x, y, z in (io.load(out .. '/drops.txt') or ''):gmatch('(%S+) (%S+) (%S+)') do
  drops[#drops + 1] = vec3(tonumber(x), tonumber(y), tonumber(z))
end
local function dropCars()
  local car = ac.getCar(0)
  if di > 0 and t - dt0 > 0.2 then
    local w = {}
    for k = 0, 3 do w[#w + 1] = string.format('%d:%.0f', car.wheels[k].surfaceSectionIndex or -9, car.wheels[k].load or -1) end
    dres[#dres + 1] = string.format('%d %.2f %.3f %.3f %.3f %s', di, t - dt0, car.position.x, car.position.y, car.position.z, table.concat(w, ' '))
  end
  if di == 0 or t - dt0 > 1.6 then
    di = di + 1
    dt0 = t
    if di > #drops then
      io.save(out .. '/drops_result.txt', table.concat(dres, '\n'))
      io.save(out .. '/result.txt', table.concat(res, '\n'))
      return
    end
    physics.setCarPosition(0, drops[di], vec3(0, 0, 1))
    physics.setCarVelocity(0, vec3())
  end
end
function script.update(dt)
  t = t + (dt or 0)
  if not started and t > 3 then started = true ac.tryToStart(true) end
  if io.fileExists(out .. '/quit.txt') then ac.shutdownAssettoCorsa() end
  if t < 6 then return end
  if i > #pts then if di <= #drops then dropCars() end return end
  for _ = 1, 400 do
    if i > #pts then break end
    res[i] = string.format('%.3f', physics.raycastTrack(pts[i], down, %DEPTH%))
    i = i + 1
  end
end
"""


def sample(track, per_mesh):
    """(names, points local z up): random points on up-facing triangles, area weighted."""
    rng = np.random.default_rng(1)
    names, pts = [], []
    for _, name, _, T in _meshes(TRACKS / track):
        if not name.startswith(("1ROAD", "1GRAVEL", "1GROUND")):
            continue
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        L = np.linalg.norm(n, axis=1)
        ok = (L > 1e-3) & (n[:, 2] > 0.7 * L)
        if not ok.any():
            continue
        k = per_mesh * (8 if "paved" in name else 1)
        t = T[ok][rng.choice(int(ok.sum()), k, p=L[ok] / L[ok].sum())]
        u, v = rng.random(k), rng.random(k)
        f = u + v > 1
        u[f], v[f] = 1 - u[f], 1 - v[f]
        pts.append(t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0]))
        names += [name] * k
    return np.array(names), np.concatenate(pts)


def top_at(track, xy):
    """Height of the highest drivable surface at each point (nan: none)."""
    z = np.full(len(xy), np.nan)
    for _, name, _, T in _meshes(TRACKS / track):
        if not name.startswith(("1ROAD", "1GRAVEL", "1GROUND")):
            continue
        lo, hi = T[:, :, :2].min(axis=1), T[:, :, :2].max(axis=1)
        for i in np.flatnonzero(((xy >= lo.min(axis=0)) & (xy <= hi.max(axis=0))).all(axis=1)):
            p = xy[i]
            t = T[((lo <= p) & (hi >= p)).all(axis=1)]
            if not len(t):
                continue
            a, v0, v1 = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
            w = p - a[:, :2]
            with np.errstate(all="ignore"):
                den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
                u = (w[:, 0] * v1[:, 1] - v1[:, 0] * w[:, 1]) / den
                v = (v0[:, 0] * w[:, 1] - w[:, 0] * v0[:, 1]) / den
                k = (u >= 0) & (v >= 0) & (u + v <= 1)
            if k.any():
                z[i] = np.fmax(z[i], (a[:, 2] + u * v0[:, 2] + v * v1[:, 2])[k].max())
    return z


def main(track, per_mesh=40, *spots):
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ("points.txt", "result.txt", "quit.txt", "drops.txt", "drops_result.txt"):
        (OUT / f).unlink(missing_ok=True)
    names, P = sample(track, int(per_mesh))
    spots = np.array([[float(v) for v in s.split(",")] for s in spots]).reshape(-1, 2)
    paved = np.flatnonzero(np.char.find(names.astype(str), "paved") >= 0)
    drop = P[np.random.default_rng(2).choice(paved, min(3 * DROPS, len(paved)), replace=False)] if len(paved) else P[:DROPS]
    # not at the outer edge of the map (the car tips off the world there: 12 "sinks" on the country road)
    o = np.array([[a, b] for a in (-5.0, 0.0, 5.0) for b in (-5.0, 0.0, 5.0)])
    around = top_at(track, (drop[:, None, :2] + o[None]).reshape(-1, 2)).reshape(len(drop), -1)
    drop = drop[np.isfinite(around).all(axis=1)][:DROPS]
    if len(spots):
        g = np.arange(-6, 6.01, 0.25)
        G = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
        for k, c in enumerate(spots):
            q = c + G
            z = top_at(track, q)
            ok = np.isfinite(z)
            names = np.concatenate([names, np.full(int(ok.sum()), f"spot_{k}")])
            P = np.concatenate([P, np.column_stack([q, z])[ok]])
        near = (spots[:, None] + np.array([[0, 0], [1.5, 0], [0, 1.5], [-1.5, 0], [0, -1.5]])[None]).reshape(-1, 2)
        z = top_at(track, near)
        drop = np.concatenate([np.column_stack([near, z])[np.isfinite(z)], drop])
    (OUT / "drops.txt").write_text("\n".join(f"{x:.3f} {z + 0.25:.3f} {-y:.3f}" for x, y, z in drop))
    (OUT / "points.txt").write_text("\n".join(f"{x:.3f} {z + ABOVE:.3f} {-y:.3f}" for x, y, z in P))
    print(len(P), "points", flush=True)
    app = ac.ac_root() / "apps" / "lua" / "irlmap_probe"
    app.mkdir(parents=True, exist_ok=True)
    (app / "manifest.ini").write_text("[ABOUT]\nNAME = irlmap probe\n\n[CORE]\nLAZY = NONE\n", encoding="utf-8")
    (app / "irlmap_probe.lua").write_text(LUA.replace("%OUT%", str(OUT).replace("\\", "/")).replace("%DEPTH%", str(DEPTH)),
                                          encoding="utf-8")
    cfg = ac.cfg_dir()
    backup = (cfg / "race.ini").read_bytes() if (cfg / "race.ini").exists() else None
    was_vr, proc, car = ac.vr_mode(), None, "ks_toyota_gt86"
    skin = next((c["skins"][0]["id"] for c in ac.cars() if c["id"] == car and c.get("skins")), "")
    try:
        proc = ac.launch(track, car, skin, keyboard=True, vr=False)
        t0 = time.time()
        while time.time() - t0 < 420 and not (OUT / "result.txt").exists() and proc.poll() is None:
            time.sleep(1)
        time.sleep(1)
        (OUT / "quit.txt").write_text("1")
        for _ in range(30):
            if proc.poll() is not None:
                break
            time.sleep(1)
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        if backup is not None:
            (cfg / "race.ini").write_bytes(backup)
        ac.set_input(False)
        if was_vr and was_vr != "off":
            ac.set_vr(was_vr)
        shutil.rmtree(app, ignore_errors=True)
    if not (OUT / "result.txt").exists():
        print("no result (AC did not run or the probe app failed)")
        return 1
    d = np.array([float(v) for v in (OUT / "result.txt").read_text().split()])
    low = np.where(d < 0, 99.0, d - ABOVE)                  # m the solid surface lies under the visible one (99: nothing)
    report = {}
    for nm in dict.fromkeys(names):
        q = low[names == nm]
        report[nm] = {"n": len(q), "none": int((q > 90).sum()), "low": int(((q > TOL) & (q <= 90)).sum()),
                      "median_mm": round(float(np.median(q[q < 90]) * 1000), 1) if (q < 90).any() else None}
    miss = [[n_, *np.round(p, 2).tolist()] for n_, p, q in zip(names, P, low) if q > 90]
    (OUT / f"{track}.json").write_text(json.dumps({"meshes": report, "missing": miss[:5000]}, indent=0))
    rows = [ln.split() for ln in (OUT / "drops_result.txt").read_text().splitlines()]
    fell = 0
    lasts = {int(r[0]): r for r in rows}
    end = np.array([[float(r[2]), -float(r[4])] for r in lasts.values()])
    ground = dict(zip(lasts, top_at(track, end)))       # where it stands now: it may have rolled or tipped off a ledge
    for k, p in enumerate(drop, start=1):
        last = [lasts[k]] if k in lasts else []
        if last and not float(last[0][3]) > ground[k] - 0.3:
            fell += 1
            print(f"car sinks at {p[0]:.1f} {p[1]:.1f} z {p[2]:.2f}: {float(last[0][3]) - p[2]:.2f} m after 1.6 s, wheels {last[0][5:]}")
    print(f"car put down at {len(drop)} places: {fell} times it sank")
    kinds = {}
    for nm, r in report.items():
        k = "paved " + nm.split("_")[-1] if "paved" in nm else nm.split("_")[0] + (" " + nm.split("_")[1] if not nm.split("_")[1].lstrip("m-").isdigit() else "")
        a = kinds.setdefault(k, [0, 0, 0])
        a[0] += r["n"]; a[1] += r["low"]; a[2] += r["none"]                                    # noqa: E702
    for k, (n, lo, no) in kinds.items():
        print(f"{k:24s} {n:7d} points, too low {lo:6d} ({100 * lo / n:.1f} %), nothing {no:6d} ({100 * no / n:.1f} %)")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
