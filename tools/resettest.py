"""In-game test of the automatic car reset (round 20), no human needed:

    py tools/resettest.py [track] [car]

A probe Lua app drives scenarios with ac.overrideCarControls / physics.* and the irlmap_hud app reacts:
  1. gentle   : car 7 m beside the road, rolls slowly back onto it (gas 0.35)       -> NO reset
  2. reverse  : off the road in reverse gear for 4 s                               -> NO reset
  3. impact   : 100 km/h on the road, stopped dead in one frame (a wall)           -> ONE reset: on the road,
                pointing along the course, forward gear, rolling 20-60 km/h
  4. again    : a second impact 2 s after that reset (cool-down)                   -> NO reset
  5. rearm    : drive 12 s on the road (re-arms after 8 s + 50 m)
  6. stuck    : 15 m off the road, full gas with the handbrake on                  -> ONE reset after ~5 s
Rollover cannot be staged (setCarPosition always puts the car upright).
Results: cache/shots/resettest/result.json, probe.txt, hud.log, a screenshot per stage.
The user's race.ini / controls / VR mode are restored by the launch helpers.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import drivetest as D  # noqa: E402
from irlmap import ac  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "cache" / "shots" / "resettest"

PROBE = r"""
local out = '%OUT%'
local car = ac.getCar(0)
local road = JSON.parse(io.load(ac.getTrackDataFilename('irlmap_road.json')))
local P = {}
for i, q in ipairs(road.pts) do P[i] = vec3(q[1], q[2], q[3]) end
local N = #P
local function dirAt(i)
  local a, b = P[math.max(1, i - 2)], P[math.min(N, i + 2)]
  return vec3(b.x - a.x, 0, b.z - a.z):normalize()
end
local function nearest(p)
  local best, bd = 1, 1e18
  for i = 1, N do local dx, dz = P[i].x - p.x, P[i].z - p.z; local d = dx*dx + dz*dz; if d < bd then bd, best = d, i end end
  return best, math.sqrt(bd)
end
-- a straight piece of road: smallest heading change over 30 points, searched from 15 % on
local function straight(from)
  local best, bc = from, 1e9
  for i = from, math.min(N - 40, from + 600), 5 do
    local c = 1 - dirAt(i):dot(dirAt(i + 30))
    if c < bc then bc, best = c, i end
  end
  return best
end
local S = straight(math.floor(N * 0.15))
local ctl = nil
local t, st, stT, acc, lines, started = 0, 'wait', 0, 0, {}, false
local function stage(name) st, stT = name, 0; io.save(out .. '/stage.txt', name) end
local function place(i, side, yaw, v)
  local d = dirAt(i)
  local right = vec3(-d.z, 0, d.x)
  local c, s = math.cos(yaw), math.sin(yaw)
  local f = vec3(d.x * c - right.x * s, 0, d.z * c - right.z * s):normalize()
  physics.setCarPosition(0, P[i] + right * side + vec3(0, 0.6, 0), -f)   -- back direction
  physics.setCarVelocity(0, f * (v or 0))
end
local function controls(gas, brake, hand, gear, steer)
  ctl = ctl or ac.overrideCarControls(0)
  if not ctl then return end
  ctl.gas, ctl.brake, ctl.handbrake = gas, brake, hand
  ctl.clutch = 1
  ctl.steer = steer or 0
  ctl.requestedGearIndex = gear or 1
end
local function release()
  if ctl then ctl.gas, ctl.brake, ctl.handbrake, ctl.steer, ctl.clutch = 0, 0, 0, math.huge, 1 end
end
function script.update(dt)
  dt = dt or 0
  t, stT, acc = t + dt, stT + dt, acc + dt
  local sim = ac.getSim()
  if not started and t > 3 then started = true ac.tryToStart(true) end
  if st == 'wait' then
    if sim.isSessionStarted and not sim.isInMainMenu and t > 8 then stage('gentle'); place(S, 7, 0.7, 0) end
  elseif st == 'gentle' then
    controls(0.35, 0, 0, nil, -0.15)
    if stT > 9 then stage('reverse'); place(S + 60, 8, 0, 0) end
  elseif st == 'reverse' then
    controls(0.4, 0, 0, -1, 0)
    if stT > 5 then stage('impact_run'); release(); place(S + 120, 1.5, 0, 0) end
  elseif st == 'impact_run' then
    if stT < 0.3 then place(S + 120, 1.5, 0, 28) end
    controls(0.6, 0, 0, nil, 0)
    if stT > 1.2 then
      stage('impact'); physics.setCarVelocity(0, vec3(0, 0, 0))
      -- a wall hit breaks the car: the reset has to repair it
      physics.setCarBodyDamage(0, vec4(90, 90, 90, 90)); physics.setCarEngineLife(0, 150)
      io.save(out .. '/damage_before.txt', string.format('%.1f;%.1f;%.0f', car.damage[0], car.damage[1], car.engineLifeLeft))
    end
  elseif st == 'impact' then
    if stT < 0.3 then controls(0, 1, 0, nil, 0) else release() end
    if stT > 0.1 and stT < 0.2 then physics.setCarVelocity(0, vec3(0, 0, 0)) end
    if stT > 1.5 then stage('after_impact') end
  elseif st == 'after_impact' then
    if stT > 0.2 and stT < 0.4 then
      local i = nearest(car.position)
      io.save(out .. '/after_impact.txt', string.format('%.3f;%d;%.1f;%.2f', car.look:dot(dirAt(i)), car.gear, car.speedKmh, car.up.y))
      io.save(out .. '/damage_after.txt', string.format('%.1f;%.1f;%.0f;%.1f', car.damage[0], car.damage[1], car.engineLifeLeft, car.fuel))
    end
    if stT > 2 then stage('again'); place(nearest(car.position), 1.5, 0, 28) end
  elseif st == 'again' then
    if stT > 0.5 and stT < 0.6 then physics.setCarVelocity(0, vec3(0, 0, 0)) end
    if stT < 1 then controls(0, 1, 0, nil, 0) else release() end
    if stT > 4 then stage('rearm'); release(); place(S + 150, 1.5, 0, 12) end
  elseif st == 'rearm' then
    local i = nearest(car.position)
    local d = dirAt(math.min(N, i + 6))
    local tgt = P[math.min(N, i + 4)] + vec3(-d.z, 0, d.x) * 1.5 - car.position
    local yaw = math.atan2(car.look.x * tgt.z - car.look.z * tgt.x, car.look.x * tgt.x + car.look.z * tgt.z)
    controls(0.3, 0, 0, nil, math.max(-1, math.min(1, yaw * 1.5)))
    if stT > 14 then stage('stuck'); release(); place(nearest(car.position), 15, 0, 0) end
  elseif st == 'stuck' then
    controls(1, 1, 1, 1, 0)
    if stT > 9 then stage('after_stuck'); release() end
  elseif st == 'after_stuck' then
    if stT > 1 then
      local i, off = nearest(car.position)
      io.save(out .. '/after_stuck.txt', string.format('%.3f;%d;%.1f;%.1f', car.look:dot(dirAt(i)), car.gear, car.speedKmh, off))
      stage('done')
    end
  end
  if acc >= 0.25 then
    acc = 0
    local i, off = nearest(car.position)
    lines[#lines + 1] = string.format('%.2f;%s;%.1f;%d;%.3f;%.1f;%.2f', t, st, car.speedKmh, car.gear, car.look:dot(dirAt(i)), off, car.up.y)
    io.save(out .. '/probe.txt', table.concat(lines, '\n'))
  end
  if io.fileExists(out .. '/quit.txt') then ac.shutdownAssettoCorsa() end
end
"""


def hud_log():
    f = ac.ac_root() / "apps" / "lua" / "irlmap_hud" / "hud.log"
    return f.read_text(errors="ignore").splitlines() if f.exists() else []


def resets_in(lines, a, b):
    out = []
    for ln in lines:
        p = ln.split(" ", 1)
        try:
            t = float(p[0])
        except ValueError:
            continue
        if a <= t < b and ("reset to" in ln or "incident" in ln or "armed" in ln or "ignored" in ln):
            out.append(ln)
    return out


def main(track="irl_glarus_netstal", car="ks_toyota_gt86"):
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.*"):
        f.unlink()
    app = ac.ac_root() / "apps" / "lua" / "irlmap_probe"
    app.mkdir(parents=True, exist_ok=True)
    (app / "manifest.ini").write_text("[ABOUT]\nNAME = irlmap probe\n\n[CORE]\nLAZY = NONE\n", encoding="utf-8")
    (app / "irlmap_probe.lua").write_text(PROBE.replace("%OUT%", str(OUT).replace("\\", "/")), encoding="utf-8")
    cfg = ac.cfg_dir()
    backup = (cfg / "race.ini").read_bytes() if (cfg / "race.ini").exists() else None
    was_vr = ac.vr_mode()
    skin = next((c["skins"][0]["id"] for c in ac.cars() if c["id"] == car and c.get("skins")), "")
    res = {"stages": {}}
    proc = None
    try:
        proc = ac.launch(track, car, skin, keyboard=True, vr=False,
                         hud={"timer": {"auto_open": True, "auto_reset": True}})
        seen, t0 = None, time.time()
        stage_f = OUT / "stage.txt"
        while time.time() - t0 < 300:
            s = stage_f.read_text().strip() if stage_f.exists() else None
            if s != seen and s:
                if seen is None:
                    D.focus_ac()
                seen = s
                if s == "done":
                    break
                time.sleep(1.2 if s not in ("after_impact", "after_stuck") else 0.3)
                D.screenshot(OUT / f"{s}.jpg")
            time.sleep(0.2)
        res["finished"] = seen == "done"
        time.sleep(1)
        rows = [r.split(";") for r in (OUT / "probe.txt").read_text().splitlines()] if (OUT / "probe.txt").exists() else []
        hl = hud_log()
        spans = {}
        for r in rows:
            spans.setdefault(r[1], [float(r[0]), float(r[0])])[1] = float(r[0]) + 0.25
        # hud.log clock = unpaused driving time of the HUD app; the probe's t runs from app start -> align on 'start'
        res["probe_spans"] = spans
        res["hud_log"] = [ln for ln in hl if any(k in ln for k in ("reset", "incident", "armed", "ignored"))]
        for name in ("damage_before", "damage_after"):
            f = OUT / f"{name}.txt"
            if f.exists():
                res[name] = f.read_text()
        for name in ("after_impact", "after_stuck"):
            f = OUT / f"{name}.txt"
            if f.exists():
                p = f.read_text().split(";")
                res["stages"][name] = {"look_dot_road": float(p[0]), "gear": int(p[1]), "kmh": float(p[2]), "extra": float(p[3])}
        (OUT / "quit.txt").write_text("1")
        for _ in range(40):
            if proc.poll() is not None:
                break
            time.sleep(1)
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        import shutil
        shutil.rmtree(app, ignore_errors=True)   # (left behind, it shut every later AC start down)
        if backup is not None:
            (cfg / "race.ini").write_bytes(backup)
        ac.set_input(False)
        if was_vr and was_vr != "off":
            ac.set_vr(was_vr)
        (OUT / "result.json").write_text(json.dumps(res, indent=1))
        f = ac.ac_root() / "apps" / "lua" / "irlmap_hud" / "hud.log"
        if f.exists():
            (OUT / "hud.log").write_bytes(f.read_bytes())
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
