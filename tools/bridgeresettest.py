"""In-game test: does pressing R again and again at the same stuck place move the car further back each
time (round C; the car was stuck on a bridge: every reset put the car back to the same spot)?

    py tools/bridgeresettest.py <track> <road mesh prefix> [car]
    e.g. py tools/bridgeresettest.py irl_bern_altstadt 1ROAD_362_

The probe app drives the car along the road mesh (its vertices sorted along the main axis) for 12 s so the
HUD collects good places, stops it at 75 % of the way, then three times: puts the car back at that stop,
the probe asks irlmap_hud for a reset (shared event, same code as R), and writes where the car went. Expected: three different places, each
further back along the road than the one before.
Results in cache/shots/bridgereset/result.json (+ hud.log)."""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import drivetest as D  # noqa: E402
from irlmap import ac  # noqa: E402
from irlmap.export import kn5  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "cache" / "shots" / "bridgereset"
PROBE = r"""
local out = '%OUT%'
local P = {%PTS%}
local N = #P
local car = ac.getCar(0)
local ctl = nil
local t, st, stT, started = 0, 'wait', 0, false
local res = {}
local function stage(name) st, stT = name, 0; io.save(out .. '/stage.txt', name) end
local function dirAt(i)
  local a, b = P[math.max(1, i - 2)], P[math.min(N, i + 2)]
  return vec3(b.x - a.x, 0, b.z - a.z):normalize()
end
local function nearest(p)
  local best, bd = 1, 1e18
  for i = 1, N do local dx, dz = P[i].x - p.x, P[i].z - p.z; local d = dx*dx + dz*dz; if d < bd then bd, best = d, i end end
  return best, math.sqrt(bd)
end
local function controls(gas, brake, steer)
  ctl = ctl or ac.overrideCarControls(0)
  if not ctl then return end
  ctl.gas, ctl.brake, ctl.handbrake, ctl.clutch, ctl.steer = gas, brake, 0, 1, steer or 0
  ctl.requestedGearIndex = 2
end
local function release()
  if ctl then ctl.gas, ctl.brake, ctl.handbrake, ctl.steer, ctl.clutch = 0, 0, 0, math.huge, 1 end
end
local asked = false
local STOP = math.floor(N * 0.75)
local function putAtStop()
  local d = dirAt(STOP)
  physics.setCarPosition(0, P[STOP] + vec3(0, 0.6, 0), -d)
  physics.setCarVelocity(0, vec3(0, 0, 0))
end
function script.update(dt)
  dt = dt or 0
  t, stT = t + dt, stT + dt
  local sim = ac.getSim()
  if not started and t > 3 then started = true ac.tryToStart(true) end
  if st == 'wait' then
    if sim.isSessionStarted and not sim.isInMainMenu and t > 8 then
      stage('drive')
      local d = dirAt(3)
      physics.setCarPosition(0, P[3] + vec3(0, 0.6, 0), -d)
      physics.setCarVelocity(0, d * 10)
    end
  elseif st == 'drive' then
    local i = nearest(car.position)
    local tgt = P[math.min(N, i + 6)] - car.position
    local yaw = math.atan2(car.look.x * tgt.z - car.look.z * tgt.x, car.look.x * tgt.x + car.look.z * tgt.z)
    controls(car.speedKmh < 35 and 0.5 or 0, 0, math.max(-1, math.min(1, yaw * 1.5)))
    if i >= STOP or stT > 25 then stage('press1'); release(); putAtStop() end
  elseif st == 'press1' or st == 'press2' or st == 'press3' then
    controls(0, 1, 0)
    if stT > 1.5 and not asked then asked = true; ac.broadcastSharedEvent('irlmap.reset_car') end
    if stT > 4 then
      asked = false
      local i, off = nearest(car.position)
      res[#res + 1] = string.format('%s;%d;%.1f;%.1f;%.1f;%.1f', st, i, off, car.position.x, car.position.y, car.position.z)
      io.save(out .. '/res.txt', table.concat(res, '\n'))
      if st == 'press3' then stage('done') else
        stage(st == 'press1' and 'press2' or 'press3'); release(); putAtStop()
      end
    end
  end
  io.save(out .. '/pos.txt', string.format('%.2f;%.2f', car.position.x, car.position.z))
  if io.fileExists(out .. '/quit.txt') then ac.shutdownAssettoCorsa() end
end
"""


def road_points(track, prefix):
    pts = []
    for f in sorted((ac.tracks_dir() / track).glob("*.kn5")):
        _, _, _, root = kn5.read(str(f))
        for nd, _ in kn5.walk(root):
            if nd.cls == 2 and nd.verts is not None and nd.name.startswith(prefix):
                pts.append(np.array(nd.verts["pos"], float))
    q = np.concatenate(pts)                      # AC frame: x east, y up, z south
    xz = q[:, [0, 2]]
    c = xz.mean(axis=0)
    ax = np.linalg.eigh(np.cov((xz - c).T))[1][:, -1]
    s = (xz - c) @ ax
    out = []
    for a in np.arange(s.min() + 2, s.max() - 2, 2.0):
        m = np.abs(s - a) < 1.0
        if m.sum() >= 2:
            out.append(q[m].mean(axis=0))
    return np.array(out)


def main(track, prefix, car="ks_toyota_gt86"):
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.*"):
        f.unlink()
    P = road_points(track, prefix)
    print(f"{len(P)} road points, {np.linalg.norm(np.diff(P, axis=0), axis=1).sum():.0f} m")
    pts = ", ".join(f"vec3({x:.2f}, {y + 0.1:.2f}, {z:.2f})" for x, y, z in P)
    app = ac.ac_root() / "apps" / "lua" / "irlmap_probe"
    app.mkdir(parents=True, exist_ok=True)
    (app / "manifest.ini").write_text("[ABOUT]\nNAME = irlmap probe\n\n[CORE]\nLAZY = NONE\n", encoding="utf-8")
    (app / "irlmap_probe.lua").write_text(PROBE.replace("%OUT%", str(OUT).replace("\\", "/")).replace("%PTS%", pts),
                                          encoding="utf-8")
    cfg = ac.cfg_dir()
    backup = (cfg / "race.ini").read_bytes() if (cfg / "race.ini").exists() else None
    was_vr = ac.vr_mode()
    skin = next((c["skins"][0]["id"] for c in ac.cars() if c["id"] == car and c.get("skins")), "")
    proc, res = None, {}
    try:
        proc = ac.launch(track, car, skin, keyboard=True, vr=False,
                         hud={"timer": {"auto_open": True, "auto_reset": False}})
        seen, t0 = None, time.time()
        stage_f = OUT / "stage.txt"
        while time.time() - t0 < 240:
            s = stage_f.read_text().strip() if stage_f.exists() else None
            if s and s != seen:
                seen = s
                if s == "done":
                    break
            time.sleep(0.2)
        rows = [r.split(";") for r in (OUT / "res.txt").read_text().splitlines()] if (OUT / "res.txt").exists() else []
        res["finished"] = seen == "done"
        res["points"] = len(P)
        res["stop_index"] = int(len(P) * 0.75)
        res["after_press"] = [{"stage": r[0], "index": int(r[1]), "off_m": float(r[2])} for r in rows]
        idx = [int(r[1]) for r in rows]
        res["pass"] = len(idx) == 3 and idx[0] < res["stop_index"] and idx[1] < idx[0] and idx[2] < idx[1]
        (OUT / "quit.txt").write_text("1")
        for _ in range(40):
            if proc.poll() is not None:
                break
            time.sleep(1)
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        import shutil
        shutil.rmtree(app, ignore_errors=True)
        if backup is not None:
            (cfg / "race.ini").write_bytes(backup)
        ac.set_input(False)
        if was_vr and was_vr != "off":
            ac.set_vr(was_vr)
        f = ac.ac_root() / "apps" / "lua" / "irlmap_hud" / "hud.log"
        if f.exists():
            (OUT / "hud.log").write_bytes(f.read_bytes())
        (OUT / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
