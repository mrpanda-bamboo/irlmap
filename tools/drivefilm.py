"""A real drive filmed in the game, minimised and muted (terminal tab):

    py tools/drivefilm.py <scene.json> <name> [still]

A probe app drives the car along a traffic lane among the AI cars while Assetto Corsa records its replay. Then it steps
through the replay picture by picture (60 per second), so every frame is sharp and nothing stutters, however long one
takes. scene.json: {"track", "car", "skin", "traffic", "time" (minutes), "weather", "scenes": {name: {
  "lane": 0, "at": [x, y], "kmh": 70, "drive": 14 (s), "skip": 3 (s before the film starts), "seconds": 8,
  "cars": [[lane, metres ahead of the start], [lane, x, y], ...], "pass": true (overtakes),
  "path": [[x, y, z], ...] with "gap" (m between its points) and "stop": [x, y] instead of a lane,
  "cam": "chase" | "front" | "side" | "low" | "cockpit" | "hood" | "fixed", "pos": [x, y, z], "look": [x, y, z], "fov": 50}}}
"still": only four pictures of the scene, to judge it first. Frames: %TEMP%/irlmap_film/<name>/f00000.jpg"""

import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irlmap import ac  # noqa: E402

FPS = 60
PROBE = r"""
local C = JSON.parse(io.load('%CFG%'))
local out, car = C.out, ac.getCar(0)
local LANES = JSON.parse(io.load(ac.getTrackDataFilename('irlmap_lanes.json'))).lanes
local L = LANES[(C.lane or 0) + 1]
local GAP = C.path and C.gap or 4    -- metres between two points of the way
if C.path then                       -- a way of its own: straight from point to point, one point every GAP metres
  L = { p = {}, v = {} }
  for q = 1, #C.path - 1 do
    local a, b = C.path[q], C.path[q + 1]
    local n = math.max(1, math.floor(math.sqrt((b[1] - a[1])^2 + (b[2] - a[2])^2) / GAP))
    for w = 0, n - 1 do
      local f = w / n
      for _, x in ipairs({ a[1] + (b[1] - a[1]) * f, a[3] + (b[3] - a[3]) * f, -(a[2] + (b[2] - a[2]) * f) }) do L.p[#L.p + 1] = x end
      L.v[#L.v + 1] = 999
    end
  end
end
local lane, N = {}, 0
for i = 1, #L.p - 2, 3 do N = N + 1 lane[N] = vec3(L.p[i], L.p[i + 1], L.p[i + 2]) end
local function idx(i) return L.loop and (i - 1) % (N - 1) + 1 or math.max(1, math.min(N, i)) end
local li, best = 1, 1e18
if C.at then for i = 1, N do local d = (lane[i].x - C.at[1])^2 + (lane[i].z + C.at[2])^2 if d < best then best, li = d, i end end end
local function metres(p, x, y)      -- along a lane, to the point nearest to x, y
  local s, b, bs = 0, 1e18, 0
  for i = 1, #p - 2, 3 do
    if i > 1 then s = s + math.sqrt((p[i] - p[i - 3])^2 + (p[i + 1] - p[i - 2])^2 + (p[i + 2] - p[i - 1])^2) end
    local d = (p[i] - x)^2 + (p[i + 2] + y)^2
    if d < b then b, bs = d, s end
  end
  return bs
end
local LIVE = ac.getFolder(ac.FolderID.ACApps) .. '/lua/irlmap_traffic/live.json'
local function traffic()
  local q = {}
  for _, c in ipairs(C.cars or {}) do
    if c[3] then q[#q + 1] = { c[1] + 1, metres(LANES[c[1] + 1].p, c[2], c[3]) }
    else q[#q + 1] = { c[1] + 1, metres(LANES[c[1] + 1].p, lane[li].x, -lane[li].z) + c[2] } end
  end
  if #q > 0 then io.save(LIVE, JSON.stringify({ active = #q, scene = { id = 1, cars = q, glide = true } })) end
end
local shift, sent, stopped = 0, false, false
local i0 = li
local st, stT, t, ctl, started = 'wait', 0, 0, nil, false
local f0, cam, k, busy, drawn = 0, nil, 0, false, 0
local function stage(n) st, stT = n, 0 io.save(out .. '/stage.txt', n) end
local function drive()
  ctl = ctl or ac.overrideCarControls(0)
  if not ctl then return end
  local b, bi = 1e18, li
  for q = li - 3, li + 12 do local d = lane[idx(q)]:distance(car.position) if d < b then b, bi = d, idx(q) end end
  li = bi
  local ahead = idx(li + math.max(GAP < 4 and math.ceil(3.2 / GAP) or 2, math.floor(car.speedKmh / 3.6 * 0.75 / GAP) + 1))
  local along = (lane[idx(ahead + 1)] - lane[idx(ahead - 1)]):normalize()
  local side = car.look:clone():cross(car.up)
  local slow, coming = false, false
  if C.pass then
    for q = 1, ac.getSim().carsCount - 1 do
      local o = ac.getCar(q)
      local rel = o.position - car.position
      local al, la, same = rel:dot(car.look), rel:dot(side), o.look:dot(car.look)
      if math.abs(rel.y) < 3 then
        if same > 0.5 and al > -9 and al < 26 and la > -2 and la < 5.5 and o.speedKmh < (C.kmh or 60) - 5 then slow = true end
        if same < -0.5 and al > -5 and al < 120 and math.abs(la) < 9 then coming = true end
      end
    end
  end
  shift = shift + ((slow and not coming and 3.3 or 0) - shift) * math.min(1, ac.getDeltaT() * 1.6)
  local tgt = lane[ahead] - vec3(-along.z, 0, along.x) * shift - car.position
  ctl.steer = math.max(-1, math.min(1, math.atan2(tgt:dot(side), tgt:dot(car.look)) * 2.2))
  local vt = C.kmh or 60
  for q = 1, 12 do vt = math.min(vt, ((L.v or {})[idx(li + q)] or 999) * (C.push or 1.25) + q * 2) end
  for q = 1, ac.getSim().carsCount - 1 do
    local o = ac.getCar(q)
    local rel = o.position - car.position
    local al = rel:dot(car.look)
    if al > 0 and al < 45 and math.abs(rel:dot(side)) < 2.0 and o.look:dot(car.look) > 0.2 then
      vt = math.min(vt, math.max(0, o.speedKmh - 4 + (al - 12)))
    end
  end
  local v = car.speedKmh
  ctl.handbrake = 0
  if C.stop then                     -- comes to a stand there: {x, y}
    local e = vec3(C.stop[1], car.position.y, -C.stop[2]) - car.position
    local rest = e:dot(car.look)
    if e:length() < 25 then vt = math.min(vt, 3.6 * math.sqrt(2 * 1.8 * math.max(0, rest - 0.1))) end
    if stopped or (e:length() < 6 and rest < 0.25) then
      stopped, ctl.gas, ctl.brake, ctl.steer = true, 0, math.min(1, 0.25 + v * 0.03), 0
      return
    end
    ctl.gas = math.max(0, math.min(0.5, (vt - v) * 0.06))
    ctl.brake = v > vt + 0.6 and math.min(1, (v - vt) * 0.09) or 0
    return
  end
  ctl.gas = math.max(0, math.min(1, (vt - v) * 0.1))
  ctl.brake = v > vt + 3 and math.min(1, (v - vt) * 0.06) or 0
end
local function camera(p, l, u, heading)
  local s = vec3(-heading.z, 0, heading.x)
  local from, to, up = nil, nil, vec3(0, 1, 0)
  if C.cam == 'front' then from, to = p + heading * 7.5 + s * 1.6 + up * 0.75, p + up * 0.55
  elseif C.cam == 'side' then from, to = p + s * 5.2 + heading * 1.6 + up * 0.7, p + up * 0.55 + heading * 0.4
  elseif C.cam == 'cockpit' then from, to = car.driverEyesPosition and p + car.side * car.driverEyesPosition.x + u * (car.driverEyesPosition.y + (C.eye_up or 0)) + l * (car.driverEyesPosition.z + (C.eye_on or 0)), nil up = u
  elseif C.cam == 'hood' then from, to = p + l * (C.eye_on or 0.75) + u * (C.eye_up or 1.12), nil up = u
  elseif C.cam == 'low' then         -- beside the lane: beside = {metres ahead of the start, right, up}; aim = metres further on
    local w, i = 0, i0
    while w < C.beside[1] do w = w + lane[idx(i + 1)]:distance(lane[idx(i)]) i = i + 1 end
    local d = (lane[idx(i + 1)] - lane[idx(i - 1)]):normalize()
    from = lane[idx(i)] + vec3(-d.z, 0, d.x) * C.beside[2] + up * C.beside[3]
    if C.aim then
      w = 0
      local st2 = C.aim > 0 and 1 or -1
      while w < math.abs(C.aim) do w = w + lane[idx(i + st2)]:distance(lane[idx(i)]) i = i + st2 end
      to = lane[idx(i)] + up * 0.8
    else to = p + up * 0.5 end
  elseif C.cam == 'fixed' then from, to = vec3(C.pos[1], C.pos[3], -C.pos[2]), vec3(C.look[1], C.look[3], -C.look[2])
  else from, to = p - heading * (C.back or 6.2) + up * (C.high or 1.75), p + heading * 6 + up * 0.8 end
  cam.transform.position = from
  cam.transform.look = to and (to - from):normalize() or l
  cam.transform.up = up
  cam.fov, cam.ownShare = C.fov or 50, 1
end
function script.update(dt)
  dt = dt or 0
  t, stT = t + dt, stT + dt
  local sim = ac.getSim()
  if not started and t > 3 then started = true ac.tryToStart(true) end
  if st == 'wait' then
    if not sent and t > (C.settle or 25) - 1.2 then sent = true traffic() end
    if sim.isSessionStarted and not sim.isInMainMenu and t > (C.settle or 25) then
      local d = (lane[idx(li + 2)] - lane[idx(li)]):normalize()
      physics.setCarPosition(0, lane[li] + vec3(0, 0.3, 0), -d)
      if C.lights then ac.setHeadlights(true) end
      physics.setCarVelocity(0, d * (C.kmh or 60) / 3.6 * 0.8)
      stage('drive')
    end
  elseif st == 'drive' then
    drive()
    if stT > (C.skip or 3) and f0 == 0 then f0 = sim.replayFrames end
    if stT > (C.skip or 3) + C.seconds + 1 then
      io.save(out .. '/replay.txt', f0 .. ' ' .. sim.replayFrames .. ' ' .. sim.replayFrameMs)
      ac.tryToToggleReplay(true, 5)
      stage('replay')
    end
  end
end
-- The replay stands still while the pictures are made (it would run on between placing it and taking the picture: the
-- cars jumped back and forth). First every recorded moment is read once, then the camera's way is made from them, smoothed.
local way, r, asked, last = {}, 0, false, 0
local function mean(key, at, width)
  local sum, w = vec3(), 0
  for q = math.max(1, math.floor(at - 3 * width)), math.min(#way, math.ceil(at + 3 * width)) do
    local g = math.exp(-0.5 * ((q - at) / width)^2)
    sum, w = sum + way[q][key] * g, w + g
  end
  return sum / w
end
function script.frame()
  local sim = ac.getSim()
  if st ~= 'replay' or not sim.isReplayActive then return end
  cam = cam or ac.grabCamera('irlmap film')
  if not cam then return end
  if not asked then
    asked = true
    if not ac.trySimKeyPressCommand('Pause Replay') then io.save(out .. '/error.txt', 'no pause') end
    last = math.min(sim.replayFrames - 2, f0 + math.ceil(C.seconds * %FPS%) + 40)
  end
  if busy then return end
  drawn = drawn + 1
  local first = f0 - 40
  if r <= last - first then          -- read the way
    ac.setReplayPosition(first + r, 0)
    if drawn < (r == 0 and 60 or 3) then return end
    local others = {}
    for q = 1, sim.carsCount - 1 do local o = ac.getCar(q).position others[q] = string.format('%.4f %.4f %.4f', o.x, o.y, o.z) end
    way[#way + 1] = { p = car.position:clone(), l = car.look:clone(), u = car.up:clone(), o = table.concat(others, ' ') }
    r, drawn = r + 1, 0
    if r > last - first then
      local t2 = {}
      for q, w in ipairs(way) do t2[q] = string.format('%.4f %.4f %.4f ', w.p.x, w.p.y, w.p.z) .. w.o end
      io.save(out .. '/way.txt', table.concat(t2, '\n'))
    end
    return
  end
  -- one recorded moment per picture: between two moments the game draws the cars where they were at the first one, while
  -- the camera moved on (they jumped back and forth). The film runs at 0.9 of the real speed.
  local at = f0 + k * (C.step or 1)
  ac.setReplayPosition(at, 0)
  local i = at - first + 1
  local h = mean('l', i, C.calm or 14)
  h.y = 0
  camera(mean('p', i, C.near or 3), mean('l', i, 3):normalize(), mean('u', i, 3):normalize(), h:normalize())
  if drawn < (k == 0 and 200 or C.draws or 3) then return end
  busy = true
  local x = car.position:clone()
  ac.makeScreenshot(string.format('%s/f%05d.jpg', out, k), ac.ScreenshotFormat.JPG, function()
    if x:distance(car.position) > 0.0005 then io.save(out .. '/error.txt', 'moved at ' .. k) end
    busy, drawn, k = false, 0, k + 1
    if k * (C.step or 1) >= C.seconds * %FPS% then io.save(out .. '/done.txt', tostring(k)) ac.shutdownAssettoCorsa() end
  end)
end
"""


def _set(path, pairs):
    old = path.read_bytes()
    text = old.decode("utf-8", "ignore")
    for key, value in pairs.items():
        text = re.sub(rf"(?m)^{key}=[^\s;]*", f"{key}={value}", text)
    path.write_bytes(text.encode("utf-8"))
    return old


def main(scene_file, name, still=None):
    if ac.is_running():
        raise SystemExit("Assetto Corsa is running: not touched")
    film = json.loads(Path(scene_file).read_text(encoding="utf-8"))
    c = {**film, **film["scenes"][name]}
    c.pop("scenes")
    out = Path(tempfile.gettempdir()) / "irlmap_film" / name   # (gigabytes: not into a synced folder)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    c["out"] = out.as_posix()
    if still:
        c["step"] = max(int(c["seconds"] * FPS / 4), 1)
    (out / "scene.json").write_text(json.dumps(c), encoding="utf-8")
    ac.QUIET = True
    app = ac.ac_root() / "apps" / "lua" / "irlmap_probe"
    app.mkdir(parents=True, exist_ok=True)
    (app / "manifest.ini").write_text("[ABOUT]\nNAME = irlmap probe\n\n[CORE]\nLAZY = NONE\n\n"
                                      "[SIM_CALLBACKS]\nFRAME_BEGIN = frame\n", encoding="utf-8")
    (app / "irlmap_probe.lua").write_text(PROBE.replace("%CFG%", (out / "scene.json").as_posix()).replace("%FPS%", str(FPS)),
                                          encoding="utf-8")
    race, replay = ac.cfg_dir() / "race.ini", ac.cfg_dir() / "replay.ini"
    backup = race.read_bytes() if race.exists() else None
    old_replay = _set(replay, {"MAX_SIZE_MB": 600, "LEVEL": 4}) if replay.exists() else None
    # no tyre smoke: it runs on in real time while a picture is made, and piles up into a white cloud
    video, particles = ac.cfg_dir() / "video.ini", ac.cfg_dir() / "extension" / "particles_fx.ini"
    smoke = re.search(r"(?m)^SMOKE=([^\s;]*)", video.read_text(encoding="utf-8", errors="ignore")) if video.exists() else None
    shots = ac.cfg_dir() / "extension" / "nice_screenshots.ini"
    old_shots = shots.read_bytes() if shots.exists() else None
    old_particles = particles.read_bytes() if particles.exists() else None
    assists = ac.cfg_dir() / "assists.ini"
    old_assists = assists.read_bytes() if assists.exists() else None
    was_vr, proc = ac.vr_mode(), None
    skins = next(([s["id"] for s in q["skins"]] for q in ac.cars() if q["id"] == c["car"]), [""])
    try:
        if smoke:
            _set(video, {"SMOKE": 0})
        if old_assists is not None:         # no arrows of the ideal line in the film
            _set(assists, {"IDEAL_LINE": 0})
        if old_particles is not None:
            particles.with_suffix(".ini.irlmap-backup").write_bytes(old_particles)
        particles.parent.mkdir(parents=True, exist_ok=True)
        particles.write_text("[BASIC]\nENABLED=0\n\n[SMOKE]\nENABLED=0\n", encoding="utf-8")
        if old_shots is not None:
            shots.with_suffix(".ini.irlmap-backup").write_bytes(old_shots)
        shots.write_text(f"[WINDOWS_IMAGING_COMPONENT]\nQUALITY=95\n\n[ACCUMULATION_AA]\nRESOLUTION_MULTIPLIER=1\nSHARPENING=0\n"
                         f"ITERATIONS={c.get('samples', 16)}\nSAVE_DELAY=0\n", encoding="utf-8")
        proc = ac.launch(c["track"], c["car"], c.get("skin") or skins[0], keyboard=True, vr=False,
                         session={"wind": 0, "time_mult": 0},    # (clouds, sun and shadows stand still)
                         time_of_day_min=c.get("time", 14 * 60), weather=c.get("weather", "clear"), 
                         traffic=ac.traffic_cars(c.get("traffic", "normal"), c["track"], seed=c.get("seed", 7)),
                         hud={"timer": {"auto_open": False, "auto_reset": False}})
        t0 = time.time()
        while proc.poll() is None and time.time() - t0 < c.get("timeout", 2400) and not (out / "done.txt").exists():
            time.sleep(1)
        for _ in range(20):
            if proc.poll() is not None:
                break
            time.sleep(1)
        print(f"{len(list(out.glob('f*.jpg')))} pictures in {time.time() - t0:.0f} s", flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        shutil.rmtree(app, ignore_errors=True)
        (ac.ac_root() / "apps" / "lua" / "irlmap_traffic" / "live.json").unlink(missing_ok=True)
        if backup is not None:
            race.write_bytes(backup)
        if old_replay is not None:
            replay.write_bytes(old_replay)
        if smoke:
            _set(video, {"SMOKE": smoke[1]})
        if old_particles is not None:
            particles.write_bytes(old_particles)
            particles.with_suffix(".ini.irlmap-backup").unlink(missing_ok=True)
        else:
            particles.unlink(missing_ok=True)
        if old_shots is not None:
            shots.write_bytes(old_shots)
            shots.with_suffix(".ini.irlmap-backup").unlink(missing_ok=True)
        else:
            shots.unlink(missing_ok=True)
        ac.set_input(False)
        if old_assists is not None:   # (after set_input, which puts its own backup back)
            line = re.search(rb"(?m)^IDEAL_LINE=([^\s;]*)", old_assists)
            if line:
                _set(assists, {"IDEAL_LINE": line[1].decode()})
        if was_vr and was_vr != "off":
            ac.set_vr(was_vr)


if __name__ == "__main__":
    main(*sys.argv[1:])
