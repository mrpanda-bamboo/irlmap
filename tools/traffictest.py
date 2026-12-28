"""In-game test of the traffic (round 19) without a human:

    py tools/traffictest.py <track> [level] [stand_s] [drive_s]

AC starts with the traffic cars of `level` (normal = 12). A probe app
1. keeps the player car standing at the start for stand_s seconds (traffic passes in both directions),
2. then drives it along the forward traffic lane (pure pursuit, up to 60 km/h, keeps its distance) for
   drive_s seconds, so the traffic has to cope with a moving player,
and logs every 0.5 s: player position/speed, every traffic car (position, speed, distance to the player),
contacts between the player and other cars. AC runs minimised and muted.
Results: cache/shots/traffictest/ (probe.txt, traffic.log of the app, hud.log of the timer, result.json).
The user's race.ini, controls and VR mode are restored at the end.
"""

import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import drivetest as D  # noqa: E402
from irlmap import ac  # noqa: E402

ac.QUIET = True   # minimised + muted (irlmap/quiet.py): no focus, no desktop screenshots

OUT = Path(__file__).resolve().parents[1] / "cache" / "shots" / "traffictest"
D.OUT = OUT

PROBE = r"""
local out = '%OUT%'
local STAND, DRIVE = %STAND%, %DRIVE%
local car = ac.getCar(0)
local t, acc, lines, started = 0, 0, {}, false
local lane, laneV, laneLoop = nil, {}, false
do
  local f = ac.getTrackDataFilename('irlmap_lanes.json')
  if io.fileExists(f) then
    local L = JSON.parse(io.load(f)).lanes[1]
    lane, laneV, laneLoop = {}, L.v or {}, L.loop and true or false
    for i = 1, #L.p - 2, 3 do lane[#lane + 1] = vec3(L.p[i], L.p[i + 1], L.p[i + 2]) end
  end
end
local li, ctl, contacts = 1, nil, 0
local shot, cam, nextShot, nShot = nil, nil, 32, 0
-- 5 m from the side, then along the road and zoomed in: past the distance where the car's model changes, and back
local DIST = { 5, 20, 33, 38, 50, 70, 45, 12 }
local M, calm, part = {}, {}, 0
local function gapOf(o, w)      -- air under a tyre (m)
  local h = o.wheels[w]
  local d = physics.raycastTrack(h.position, vec3(0, -1, 0), 2)
  return d > 0 and d - h.tyreRadius or -1
end
local function nearestLane(p)
  local best, bi = 1e18, li
  for k = li - 5, li + 10 do   -- (40 reached the way back of a lap on the same street: Basel)
    local i = laneLoop and (k - 1) % (#lane - 1) + 1 or math.max(1, math.min(#lane, k))
    local d = lane[i]:distance(p)
    if d < best then best, bi = d, i end
  end
  if best > 15 then
    for i = 1, #lane do local d = lane[i]:distance(p) if d < best then best, bi = d, i end end
  end
  return bi
end
function script.update(dt)
  dt = dt or 0
  t, acc = t + dt, acc + dt
  if not started and t > 3 then started = true ac.tryToStart(true) end
  ctl = ctl or ac.overrideCarControls(0)
  local sim = ac.getSim()
  if ctl and lane then
    if t < STAND then
      ctl.gas, ctl.brake, ctl.handbrake, ctl.steer = 0, 1, 1, 0
    elseif t < STAND + DRIVE then
      li = nearestLane(car.position)
      local ahead = li + math.max(2, math.floor(car.speedKmh / 3.6 * 0.75 / 4) + 1)   -- (16 m ahead at 27 km/h cut tight corners over the kerb)
      ahead = laneLoop and (ahead - 1) % (#lane - 1) + 1 or math.min(#lane, ahead)
      local tgt = lane[ahead] - car.position
      local side = car.look:clone():cross(car.up)
      local ang = math.atan2(tgt:dot(side), tgt:dot(car.look))
      ctl.steer = math.max(-1, math.min(1, ang * 2.2))
      local vt = %VMAX%
      for k = 1, 10 do                        -- the lane's own speed ahead (corners)
        local j = laneLoop and (li + k - 1) % (#lane - 1) + 1 or math.min(#lane, li + k)
        vt = math.min(vt, (laneV[j] or 999) + k * 2)
      end
      for k = 1, sim.carsCount - 1 do
        local o = ac.getCar(k)
        local rel = o.position - car.position
        local al = rel:dot(car.look)
        if al > 0 and al < 50 and math.abs(rel:dot(side)) < 2.5 and o.look:dot(car.look) > 0.2 then
          vt = math.min(vt, math.max(0, o.speedKmh - 5 + (al - 15)))
        end
      end
      local v = car.speedKmh
      ctl.handbrake = 0
      ctl.gas = math.max(0, math.min(0.7, (vt - v) * 0.08))
      ctl.brake = v > vt + 2 and math.min(1, (v - vt) * 0.08) or 0
    else
      ctl.gas, ctl.brake, ctl.steer = 0, 1, 0
    end
  end
  if car.collidedWith and car.collidedWith > 0 and car.collisionDepth > 0 then contacts = contacts + 1 end
  -- how calmly the traffic moves: yaw rate changes, drift angle, tyre slip, every frame
  if t > 15 and dt > 0.001 then
    for k = 1, sim.carsCount - 1 do
      local o = ac.getCar(k)
      local q = M[k]
      local h, p = math.atan2(o.look.x, o.look.z), o.position:clone()
      if q and o.speedKmh > 10 and p:distance(q.p) < 3 then
        local w = (h - q.h + math.pi) % (2 * math.pi) - math.pi
        w = w / dt
        local mv = p - q.p
        local drift = 0
        if mv:length() > 0.05 then drift = math.abs(math.deg(math.atan2(mv.x * o.look.z - mv.z * o.look.x, mv.x * o.look.x + mv.z * o.look.z))) end
        local slip = 0
        for i = 0, 3 do slip = math.max(slip, o.wheels[i].ndSlip or 0) end
        if q.w then calm[#calm + 1] = string.format('%d,%.3f,%.2f,%.2f,%.2f,%.4f,%.1f,%.2f,%.2f,%d,%.2f,%.1f,%.1f,%.1f,%.1f,%.0f,%.0f,%.3f,%.3f', k, w, math.abs(w - q.w) / dt, drift, slip, dt, o.speedKmh, o.brake, o.handbrake, o.gear, o.clutch, o.wheels[0].angularSpeed, o.wheels[1].angularSpeed, o.wheels[2].angularSpeed, o.wheels[3].angularSpeed, o.wheels[0].load, o.wheels[2].load, gapOf(o, 0), gapOf(o, 2)) end
        M[k] = {h = h, p = p, w = w}
      else M[k] = {h = h, p = p} end
    end
    if #calm > 4000 then io.save(out .. '/calm_' .. part .. '.txt', table.concat(calm, '\n')) part = part + 1 calm = {} end
  end
  if %SHOT% and t > 30 and not shot then
    for k = 1, sim.carsCount - 1 do
      local o = ac.getCar(k)
      if not shot and o.speedKmh > 30 then
        shot = k
        cam = ac.grabCamera('irlmap test')
      end
    end
  end
  if shot and cam then
    local o = ac.getCar(shot)
    local s = o.look:clone():cross(o.up)
    local d = DIST[math.max(1, math.min(t > nextShot - 0.8 and nShot + 1 or nShot, #DIST))]
    local from = o.position + s * 5 + o.up * 0.9 + o.velocity * dt
    if d > 5 then from = o.position - o.look * d + s * (d * 0.12) + vec3(0, 1 + d * 0.06, 0) + o.velocity * dt end
    cam.transform.position = from
    cam.transform.look = (o.position + o.up * 0.5 + o.velocity * dt - from):normalize()
    cam.transform.up = vec3(0, 1, 0)
    cam.fov, cam.ownShare = d > 5 and math.deg(2 * math.atan(1.7 / d)) or 40, 1
    if t > nextShot and nShot < #DIST and not ac.getSim().isMakingScreenshot then
      nextShot, nShot = t + 1.5, nShot + 1
      ac.makeScreenshot(out .. '/car_' .. nShot .. '.jpg', ac.ScreenshotFormat.JPG, function() end)
    end
  end
  if io.fileExists(out .. '/quit.txt') then ac.shutdownAssettoCorsa() end
  if acc < 0.5 then return end
  acc = 0
  local parts = {}
  for k = 1, sim.carsCount - 1 do
    local o = ac.getCar(k)
    local rel = o.position - car.position
    parts[#parts + 1] = string.format('%d,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.2f', k, o.position.x, o.position.z, o.speedKmh,
      o.position:distance(car.position), rel:dot(car.look), rel:dot(car.look:clone():cross(car.up)), o.look:dot(car.look))
  end
  lines[#lines + 1] = string.format('%.2f;%.1f;%.1f;%.1f;%.1f;%d;%d;%s', t, car.speedKmh, car.position.x,
    car.position.y, car.position.z, contacts, car.collidedWith or -1, table.concat(parts, ' '))
  io.save(out .. '/probe.txt', table.concat(lines, '\n'))
end
"""


def rows():
    f = OUT / "probe.txt"
    if not f.exists():
        return []
    out = []
    for line in f.read_text().splitlines():
        p = line.split(";")
        if len(p) < 8:
            continue
        cars = []
        for c in p[7].split():
            f = c.split(",")
            car = {"k": int(f[0]), "x": float(f[1]), "z": float(f[2]), "kmh": float(f[3]), "d": float(f[4])}
            if len(f) >= 8:
                car.update(al=float(f[5]), lat=float(f[6]), same=float(f[7]))
            cars.append(car)
        out.append({"t": float(p[0]), "kmh": float(p[1]), "pos": (float(p[2]), float(p[3]), float(p[4])),
                    "contacts": int(p[5]), "hit": int(p[6]), "cars": cars})
    return out


def main(track, level="normal", stand=70, drive=120, car="ks_toyota_gt86", park=-1, vmax=60, shots=""):
    """park >= 0: halfway through the drive only that many cars stay (irlmap Settings slider, live.json)."""
    stand, drive, park = float(stand), float(drive), int(park)
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.iterdir():
        if f.is_file():
            f.unlink()
    app = ac.ac_root() / "apps" / "lua" / "irlmap_probe"
    app.mkdir(parents=True, exist_ok=True)
    (app / "manifest.ini").write_text("[ABOUT]\nNAME = irlmap probe\n\n[CORE]\nLAZY = NONE\n", encoding="utf-8")
    (app / "irlmap_probe.lua").write_text(PROBE.replace("%SHOT%", str(bool(shots)).lower()).replace("%OUT%", str(OUT).replace("\\", "/"))
                                          .replace("%VMAX%", str(float(vmax))).replace("%STAND%", str(stand)).replace("%DRIVE%", str(drive)), encoding="utf-8")
    tlog = ac.ac_root() / "apps" / "lua" / "irlmap_traffic" / "traffic.log"
    if tlog.exists():
        tlog.unlink()
    cfg = ac.cfg_dir()
    backup = (cfg / "race.ini").read_bytes() if (cfg / "race.ini").exists() else None
    was_vr = ac.vr_mode()
    skin = next((c["skins"][0]["id"] for c in ac.cars() if c["id"] == car and c.get("skins")), "")
    traffic = ac.traffic_cars(level, track, seed=7)
    result = {"track": track, "level": level, "cars": len(traffic), "models": sorted({m for m, _ in traffic})}
    proc = None
    try:
        proc = ac.launch(track, car, skin, keyboard=True, vr=False, traffic=traffic)
        t0 = time.time()
        while time.time() - t0 < 240 and len(rows()) <= 4:
            time.sleep(1)
        if len(rows()) <= 4:
            raise RuntimeError("probe app did not report (Lua error? see custom_shaders_patch.log)")
        t_end = stand + drive + 5
        while True:
            r = rows()
            if r and r[-1]["t"] > t_end:
                break
            if proc.poll() is not None:
                break
            live = ac.ac_root() / "apps" / "lua" / "irlmap_traffic" / "live.json"
            if park >= 0 and r and r[-1]["t"] > stand + drive / 2 and not live.exists():
                live.write_text(json.dumps({"active": park}))
            time.sleep(2)
        (OUT / "quit.txt").write_text("1")
        for _ in range(40):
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
        (ac.ac_root() / "apps" / "lua" / "irlmap_traffic" / "live.json").unlink(missing_ok=True)
        if tlog.exists():
            shutil.copy(tlog, OUT / "traffic.log")
        hud = ac.ac_root() / "apps" / "lua" / "irlmap_hud" / "hud.log"
        if hud.exists():
            shutil.copy(hud, OUT / "hud.log")
    r = rows()
    if r:
        moving = [x for x in r if x["t"] > 15]
        result["player_contacts"] = r[-1]["contacts"]
        result["player_max_kmh"] = max(x["kmh"] for x in r)
        result["closest_car_m"] = round(min((c["d"] for x in moving for c in x["cars"]), default=-1), 1)
        result["traffic_max_kmh"] = round(max((c["kmh"] for x in moving for c in x["cars"]), default=0), 1)
        result["cars_moving_share"] = round(sum(c["kmh"] > 5 for x in moving for c in x["cars"]) /
                                            max(1, sum(len(x["cars"]) for x in moving)), 2)
        result["cars_within_300m_avg"] = round(sum(sum(c["d"] < 300 for c in x["cars"]) for x in moving) /
                                               max(1, len(moving)), 1)
    tl = (OUT / "traffic.log").read_text() if (OUT / "traffic.log").exists() else ""
    result["respawns"] = tl.count("respawn")
    # traffic cars running into each other (centres closer than 2.2 m, both placed): share of samples and pairs
    pairs = {}
    for x in (q for q in r if q["t"] > 15):
        cs = x["cars"]
        for i, a in enumerate(cs):
            for b in cs[i + 1:]:
                if (a["x"] - b["x"]) ** 2 + (a["z"] - b["z"]) ** 2 < 2.2 ** 2:
                    pairs[(a["k"], b["k"])] = pairs.get((a["k"], b["k"]), 0) + 1
    result["car_overlaps"] = {f"{a}-{b}": n for (a, b), n in pairs.items()}
    hl = (OUT / "hud.log").read_text(errors="replace") if (OUT / "hud.log").exists() else ""
    result["timer"] = [q for q in hl.splitlines() if "line crossed" in q or " finish " in q or "auto reset" in q][-12:]
    result["placed"] = tl.count(" placed ")
    result["parked"] = tl.count(" parked ")
    if r:
        # traffic catching up from behind in the player's lane: the closest it came while the player drove
        behind = [c for x in r if x["t"] > stand + 5 and x["kmh"] > 3 for c in x["cars"]
                  if c.get("al", 0) < 0 and abs(c.get("lat", 9)) < 2.5 and c.get("same", 0) > 0.7]
        result["behind_closest_m"] = round(min((-c["al"] for c in behind), default=-1), 1)
        result["behind_samples"] = len(behind)
        hits, prev = [], 0
        for x in r:
            if x["contacts"] > prev:
                near = min(x["cars"], key=lambda c: c["d"], default=None)
                hits.append({"t": x["t"], "car": x.get("hit"), "near": near})
            prev = x["contacts"]
        result["contact_events"] = hits[:8]
    calm = [[float(v) for v in ln.split(",")] for f in OUT.glob("calm_*.txt") for ln in f.read_text().splitlines()]
    if calm:
        import numpy as np
        a = np.array(calm)
        pc = lambda c: [round(float(v), 2) for v in np.percentile(a[:, c], (50, 95, 99))]  # noqa: E731
        result["calm"] = {"frames": len(a), "fps": round(float(1 / np.median(a[:, 5]))), "yaw_accel_rad_s2 50/95/99": pc(2),
                          "drift_deg 50/95/99": pc(3), "tyre_slip 50/95/99": pc(4)}
    (OUT / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
