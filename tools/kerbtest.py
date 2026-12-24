"""In-game kerb test: the car hits the right-hand kerb at a shallow angle (60 and 100 km/h) in town.

    py tools/kerbtest.py [track] [car]

Prints the highest upward speed, tilt and time with all four wheels in the air per run.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from irlmap import ac  # noqa: E402

ac.QUIET = True   # minimised + muted (irlmap/quiet.py)

OUT = Path(__file__).resolve().parents[1] / "cache" / "shots" / "kerbtest"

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

-- town part of the road: Glarus starts in town; points 20..120 (80-480 m)
local runs = { {kmh = 60, yaw = 0.14}, {kmh = 100, yaw = 0.10}, {kmh = 100, yaw = 0.18} }
local ctl, k, st, stT, t, started, lines, peak = nil, 0, 'wait', 0, 0, false, {}, nil
local function place(i, side, yaw, v)
  local d = dirAt(i)
  local right = vec3(-d.z, 0, d.x)
  local c, s = math.cos(yaw), math.sin(yaw)
  local f = vec3(d.x * c + right.x * s, 0, d.z * c + right.z * s):normalize()   -- yaw > 0 turns towards the right kerb
  physics.setCarPosition(0, P[i] + right * side + vec3(0, 0.4, 0), -f)
  physics.setCarVelocity(0, f * v)
end
local function step(dt)
  dt = dt or 0
  t, stT = t + dt, stT + dt
  local sim = ac.getSim()
  if not started and t > 3 then started = true ac.tryToStart(true) end
  if st == 'wait' then
    if sim.isSessionStarted and not sim.isInMainMenu and t > 8 then st, stT, k = 'run', 0, 1 end
  elseif st == 'run' then
    local r = runs[k]
    if stT < 0.05 then
      local i = 30 + k * 25
      place(i, road.hw[i] - 1.6, r.yaw, r.kmh / 3.6)
      peak = { vy = 0, roll = 0, air = 0, kmh = r.kmh, yaw = r.yaw, i = i }
    else
      peak.vy = math.max(peak.vy, car.velocity.y)
      peak.roll = math.max(peak.roll, 1 - car.up.y)
      local air = 0
      for w = 0, 3 do if car.wheels[w].load < 50 then air = air + 1 end end
      if air == 4 then peak.air = peak.air + dt end
    end
    if stT > 2.5 then
      lines[#lines + 1] = string.format('%d km/h yaw %.2f at %d: max up-speed %.2f m/s, max tilt %.3f, all wheels in the air %.2f s, now %.0f km/h',
        peak.kmh, peak.yaw, peak.i, peak.vy, peak.roll, peak.air, car.speedKmh)
      io.save(out .. '/kerb.txt', table.concat(lines, '\n'))
      k = k + 1
      stT = 0
      if k > #runs then st = 'done'; io.save(out .. '/stage.txt', 'done') end
    end
  end
  if io.fileExists(out .. '/quit.txt') then ac.shutdownAssettoCorsa() end
end
local failed = false
function script.update(dt)
  if failed then return end
  local ok, err = pcall(step, dt)
  if not ok then failed = true; io.save(out .. '/error.txt', tostring(err)); io.save(out .. '/stage.txt', 'error') end
end
"""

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
    proc = None
    try:
        proc = ac.launch(track, car, "", keyboard=True, vr=False, hud={"timer": {"auto_open": False, "auto_reset": False}})
        t0 = time.time()
        while time.time() - t0 < 240 and not (OUT / "stage.txt").exists():
            time.sleep(0.5)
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
    print((OUT / "kerb.txt").read_text() if (OUT / "kerb.txt").exists() else "no result")


if __name__ == "__main__":
    main(*sys.argv[1:])
