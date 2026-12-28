-- irlmap Timer: start-to-finish timing on irlmap road tracks, a manual stopwatch, car reset, refuelling
-- at petrol stations and the distance statistics for the launcher.
-- * Run timer: starts when the car crosses the start line (a plane across the road at the START arch)
--   and stops at the finish line (ZIEL arch), in the direction of the course; crossing the start line
--   again restarts the run. Start and finish come from data/irlmap_course.json (the launcher may move them).
-- * Stopwatch: T start/stop, Y reset. Reset car: R. Keys can be changed in the launcher (config.json).
--   No Ctrl/Alt/Shift combinations: Ctrl is often bound to gear down, AC uses Ctrl+T for traction control.
-- * Reset car: the app keeps the last 30 s of the car's state; R puts the car back ~4.5 s before the last
--   incident (or 4 s back without one) onto the road line, pointing along the course, in gear, already rolling.
--   Automatic reset (on unless config.auto_reset is false): only after a real crash, a rollover or when stuck far
--   off the road (details at 'car history + reset').
-- * Refuel: drive into a green bay beside the pumps (data/irlmap_fuel.json) and stop; full after 15 s.
-- * Distance: metres driven per track are added to stats.json next to this script every 30 s.

local K = ac.KeyIndex
local track = ac.getTrackID()
local car = ac.getCar(0)
local DIR = ac.dirname()

local function readJson(path)
  if not path or not io.fileExists(path) then return nil end
  local ok, data = pcall(JSON.parse, io.load(path))
  if ok and type(data) == 'table' then return data end
  return nil
end

local course = readJson(ac.getTrackDataFilename('irlmap_course.json'))
-- An area is a town with many streets: no line, no arch and no lap until start and finish are set in the launcher
-- (user feedback). The file then only holds the loop the traffic uses.
if course and course.loop and not course.custom then course = nil end
local fuelData = readJson(ac.getTrackDataFilename('irlmap_fuel.json'))
local config = readJson(DIR .. '/config.json') or {}
local autoOpen = config.auto_open ~= false
local autoReset = config.auto_reset ~= false
local refuelOn = config.refuel ~= false
-- live changes from the in-game irlmap Settings app (apps/lua/irlmap_options/live.json)
local LIVE, liveText, liveT, liveLog = DIR .. '/../irlmap_options/live.json', nil, 1, false
local function pollLive(dt)
  liveT = liveT + dt
  if liveT < 0.5 then return end
  liveT = 0
  if not io.fileExists(LIVE) then return end
  local text = io.load(LIVE)
  if text == liveText then return end
  liveText = text
  local ok, data = pcall(JSON.parse, text)
  local t = ok and type(data) == 'table' and type(data.hud) == 'table' and data.hud.timer
  if type(t) ~= 'table' then return end
  if t.auto_reset ~= nil then autoReset = t.auto_reset ~= false end
  if t.auto_open ~= nil then autoOpen = t.auto_open ~= false end
  if t.refuel ~= nil then refuelOn = t.refuel ~= false end
  liveLog = true
end
local keys = { watch = K.T, watch_reset = K.Y, reset_car = K.R }
for name, _ in pairs(keys) do
  local v = type(config.keys) == 'table' and tonumber(config.keys[name])
  if v and v > 0 then keys[name] = v end
end

local store = ac.storage({ best = '{}' })
local best = JSON.parse(store.best) or {}
local key = track .. '/' .. ac.getCarID(0)

local clock = 0           -- seconds of unpaused driving since the app started
local logLines = {}
local function log(...)   -- small diagnostic log next to the script (read by tools/drivetest.py)
  local parts = { string.format('%.2f', clock) }
  for i = 1, select('#', ...) do parts[#parts + 1] = tostring(select(i, ...)) end
  logLines[#logLines + 1] = table.concat(parts, ' ')
  if #logLines > 300 then table.remove(logLines, 1) end
  io.save(DIR .. '/hud.log', table.concat(logLines, '\n'))
end

local function fmt(t)
  if not t then return '--:--.---' end
  local m = math.floor(t / 60)
  return string.format('%d:%06.3f', m, t - m * 60)
end

local function v3(a) return vec3(a[1], a[2], a[3]) end
local function flat(d) local v = vec3(d[1], 0, d[2]) return v:normalize() end

-- toast in the middle of the screen (fullscreenUI)
local banner = { text = nil, sub = nil, until_ = 0 }
local function say(text, sub, secs)
  banner.text, banner.sub, banner.until_ = text, sub, clock + (secs or 3)
end

------------------------------------------------------------------------------------------------ lines
-- A line is a vertical plane through p with normal n (driving direction); it counts when the car's
-- centre goes from behind (d < 0) to in front (d >= 0) within the road width (plus a margin).
local lines = {}
if course and course.start and course.finish then
  local function line(p, d, hw)
    return { p = v3(p), n = d and flat(d) or nil, hw = (hw or 4) + 4 }
  end
  lines.start = line(course.start, course.start_dir, course.start_hw)
  lines.finish = line(course.finish, course.finish_dir, course.finish_hw)
end

local function lineSide(l, p)
  if not l.n then return nil end
  local rel = p - l.p
  local d = rel:dot(l.n)
  local lateral = math.sqrt(math.max(rel.x * rel.x + rel.z * rel.z - d * d, 0))
  return d, lateral <= l.hw and math.abs(rel.y) < 8
end

local function crossed(l, prev, now)
  local d0, in0 = lineSide(l, prev)
  local d1, in1 = lineSide(l, now)
  return d0 ~= nil and d0 < 0 and d1 >= 0 and (in0 or in1)
end

------------------------------------------------------------------------------------------------ arches
local ARCH_W = { 8, 10, 12, 14, 16, 18, 20, 24 }
local arches = {}
local function placeArch(kind, l)
  if not l or not l.n then return end
  local want = 2 * (l.hw - 4) + 3      -- road width plus 1.5 m to each post
  local w = ARCH_W[#ARCH_W]
  for _, a in ipairs(ARCH_W) do if a >= want then w = a break end end
  local file = string.format('arches/%s_%d.kn5', kind, w)
  local root = ac.findNodes('trackRoot:yes')
  local ok, ref = pcall(function() return root:loadKN5(file) end)
  if ok and ref then
    ref:setPosition(l.p)
    ref:setOrientation(l.n, vec3(0, 1, 0))
    arches[kind] = ref
    log('arch', kind, w, 'loaded at', l.p)
  else
    log('arch', kind, 'failed', tostring(ref))
  end
end
if lines.start then
  placeArch('start', lines.start)
  if not course.loop then placeArch('finish', lines.finish) end   -- (a city lap has one line)
end

------------------------------------------------------------------------------------------------ run timer
local run = { state = 'armed', t = 0, last = nil, delta = nil, dist = 0 }
local prevPos = nil

local function startRun()
  run.state, run.t, run.dist, run.delta = 'running', 0, 0, nil
  say("GO", "Run started", 2)
  log("start line crossed")
end

local function finishRun()
  run.state, run.last = 'done', run.t
  local b = best[key]
  run.delta = b and (run.t - b) or nil
  if not b or run.t < b then
    best[key] = run.t
    store.best = JSON.stringify(best)
  end
  say((course.loop and 'Lap ' or 'Finish ') .. fmt(run.t), run.delta and string.format('%+.3f s to best', run.delta) or 'First time set', 6)
  log('finish', run.t)
end

------------------------------------------------------------------------------------------------ car history + reset
-- Reset (round 20, after a play test): only a REAL incident resets the car by itself, never just being off the road.
--   impact   : horizontal speed change > 5 g within 0.1-0.3 s, or > 40 km/h lost within 0.3 s (from > 30 km/h);
--              1 s later the reset happens unless the car drives on (on the road, >= 60 % of its speed before)
--   rollover : on its side or roof (up.y < 0.35) for 1.5 s
--   stuck    : < 3 km/h for 5 s with throttle, more than 8 m from the road (the stretch of road the track is built on)
-- After a reset nothing triggers again for 8 s AND until the car has driven 50 m on the road.
-- Placement: on the road line (data/irlmap_road.json, course order start -> finish) where the car was ~4 s before
-- the incident, in the right-hand lane, pointing along the road, 1st gear, rolling at 40 % of the speed before
-- (20-60 km/h). R does the same by hand. Tracks without a road line (areas) use the car's own history.
local HIST_DT, HIST_N = 0.25, 120          -- 30 s
local hist, histHead, histT = {}, 0, 0
local RESET = { impactG = 5, dropKmh = 40, fromKmh = 30, decide = 1.0, rollUp = 0.35, rollT = 1.5,
                stuckKmh = 3, stuckT = 5, stuckOff = 8, cooldown = 8, rearm = 50, back = 4.0,
                share = 0.4, vmin = 20 / 3.6, vmax = 60 / 3.6, minBack = 12 }
local crash = { t = nil, why = nil, before = 0, roll = 0, stuck = 0, lastReset = -1e9, armed = true, sinceReset = 0 }
local frames = {}                          -- last ~0.4 s of (t, horizontal velocity)

-- the road line
local road = readJson(ac.getTrackDataFilename('irlmap_road.json'))
local R = nil
-- (a city lap, road.loop, is only one of many streets of an area: the car is put back where it drove, not on the lap)
if road and not road.loop and type(road.pts) == 'table' and #road.pts > 8 then
  R = { p = {}, hw = {}, n = #road.pts, last = 1 }
  for i, q in ipairs(road.pts) do R.p[i] = v3(q); R.hw[i] = (type(road.hw) == 'table' and tonumber(road.hw[i])) or 3.5 end
  R.sign = 1                               -- course runs along the points unless start lies after finish
  if course and course.start_index and course.finish_index and course.start_index > course.finish_index then R.sign = -1 end
end

local function roadNearest(pos, full)
  if not R then return nil, 1e9 end
  local best, bd = R.last, 1e18
  local a, b = 1, R.n
  if not full then a, b = math.max(1, R.last - 60), math.min(R.n, R.last + 60) end
  for i = a, b do
    local q = R.p[i]
    local dx, dz = q.x - pos.x, q.z - pos.z
    local d = dx * dx + dz * dz
    if d < bd then bd, best = d, i end
  end
  if not full and bd > 900 then return roadNearest(pos, true) end
  R.last = best
  return best, math.sqrt(bd)
end

local function roadDir(i)
  local a, b = R.p[math.max(1, i - 2)], R.p[math.min(R.n, i + 2)]
  local d = vec3(b.x - a.x, 0, b.z - a.z) * R.sign
  if d:length() < 1e-3 then d = vec3(0, 0, 1) end
  return d:normalize()
end

local function onRoad()
  local n = 0
  for i = 0, 3 do
    local w = car.wheels[i]
    local s = w.surfaceSectionIndex
    if s == 0 or s == 2 or (s == -1 and w.surfaceType == ac.SurfaceType.Default) then n = n + 1 end
  end
  return n >= 3
end

-- Good places (round C): on the road, upright, moving; kept across resets (the 30 s history is cleared at a reset,
-- so a second reset at the same spot found nothing older and put the car back where it was stuck).
local good, GOOD_N = {}, 400
local lastReset = { pos = nil, t = -1e9, level = 0 }
local function recordGood()
  if not (onRoad() and car.up.y > 0.8 and car.speedMs > 4) then return end
  local g = good[#good]
  if g and g.pos:distance(car.position) < 4 then return end
  good[#good + 1] = { t = clock, pos = car.position:clone(), look = car.look:clone(), vel = car.velocity:clone(),
                      speed = car.speedMs }
  if #good > GOOD_N then table.remove(good, 1) end
end

local function goodBefore(target, minDist)
  for k = #good, 1, -1 do
    local g = good[k]
    if g.t <= target and g.pos:distance(car.position) >= minDist then return g end
  end
  return good[1]
end

local function record()
  recordGood()
  histHead = histHead % HIST_N + 1
  local idx, off = roadNearest(car.position)
  hist[histHead] = { t = clock, pos = car.position:clone(), look = car.look:clone(), vel = car.velocity:clone(),
                     speed = car.speedMs, road = onRoad() and car.up.y > 0.8, idx = idx, off = off }
end

local function histAt(target)               -- newest state at or before `target`, preferring one on the road
  local pick, fallback = nil, nil
  for k = 0, HIST_N - 1 do
    local h = hist[(histHead - 1 - k) % HIST_N + 1]
    if h and h.t <= target then
      fallback = fallback or h
      if h.road then pick = h break end
    end
  end
  return pick or fallback or hist[(histHead - 1) % HIST_N + 1]
end

local lastPos = nil
local function detectIncident(dt)
  local v = vec3(car.velocity.x, 0, car.velocity.z)
  -- the car was moved (pits, another app, a reset): that is no crash
  local jumped = lastPos and car.position:distance(lastPos) > car.speedMs * dt + 3
  lastPos = car.position:clone()
  if jumped then frames = {}; crash.stuck = 0; return end
  frames[#frames + 1] = { t = clock, v = v }
  while #frames > 2 and clock - frames[1].t > 0.4 do table.remove(frames, 1) end
  if crash.t then return end
  local kmh = car.speedKmh
  for _, f in ipairs(frames) do
    local span = clock - f.t
    if span >= 0.1 and span <= 0.3 then
      local was = f.v:length() * 3.6
      local g = (v - f.v):length() / span / 9.81
      if was > RESET.fromKmh and (g > RESET.impactG or was - kmh > RESET.dropKmh) then
        crash.t, crash.why, crash.before = clock, string.format('impact %.1f g, %.0f -> %.0f km/h', g, was, kmh), was / 3.6
        log('incident', crash.why)
        return
      end
    end
  end
  -- falling (off the map edge, off a bridge): over 12 m/s down for 0.8 s never happens while driving
  crash.fall = (car.velocity.y < -12) and (crash.fall or 0) + dt or 0
  if crash.fall > 0.8 then
    crash.t, crash.why, crash.before, crash.fall = clock - RESET.decide, 'fell off', 0, 0
    log('incident', crash.why)
    return
  end
  crash.roll = car.up.y < RESET.rollUp and crash.roll + dt or 0
  if crash.roll > RESET.rollT then
    crash.t, crash.why, crash.before = clock - RESET.decide, 'rolled over', 0
    log('incident', crash.why)
    return
  end
  local _, off = roadNearest(car.position)
  -- trying to get away: throttle (as the car sees it) or the engine revving well above idle
  local trying = (car.gas or 0) > 0.2 or (car.rpm or 0) > math.max(2500, (car.rpmLimiter or 7000) * 0.35)
  local farOff = (R and off > RESET.stuckOff) or (not R and not onRoad())
  local standing = farOff and car.speedKmh < RESET.stuckKmh
  if not standing then crash.standLogged = false end
  if standing and crash.stuck == 0 and not crash.standLogged then    -- once per stop (was every frame)
    crash.standLogged = true
    log(string.format('standing %.0f m off the road: gas %.2f rpm %.0f', off or -1, car.gas or -1, car.rpm or -1))
  end
  crash.stuck = (car.speedKmh < RESET.stuckKmh and trying and farOff) and crash.stuck + dt or 0
  if crash.stuck > RESET.stuckT then
    crash.t, crash.why, crash.before = clock - RESET.decide, string.format('stuck %.0f m from the road', off or -1), 0
    log('incident', crash.why)
  end
end

-- A reset also repairs the car (body, engine, suspension, tyres): after a crash into a wall the car was put back
-- on the road still broken. resetCarState repairs everything but sets the fuel, so the fuel is put back.
local function repairCar()
  local fuelNow = car.fuel
  local ok = pcall(physics.resetCarState, 0, 1.0)
  pcall(physics.setCarBodyDamage, 0, vec4(0, 0, 0, 0))
  pcall(physics.setCarEngineLife, 0, 1000)
  pcall(physics.resetColliderWears, 0)
  if fuelNow and fuelNow > 0 then pcall(physics.setCarFuel, 0, fuelNow) end
  log('repair', ok, 'damage', car.damage and car.damage[0], 'engine', car.engineLifeLeft, 'fuel', fuelNow)
end

local function resetCar(auto)
  if not physics.allowed() then
    if auto then return end
    say('Reset not available', 'This session does not let apps move the car.', 3)
    log('reset refused: physics not allowed')
    return
  end
  local when = crash.t or clock
  -- the same spot again within 40 s: the last reset did not get the car free -> go further back each time
  if lastReset.pos and clock - lastReset.t < 40 and car.position:distance(lastReset.pos) < 25 then
    lastReset.level = lastReset.level + 1
  else
    lastReset.level = 0
  end
  local level = lastReset.level
  -- back to the last place where the car was DRIVING on the road, at least minBack m away (round C, tested
  -- on the Kornhausbruecke: "4 s before" of a car that had stood still for 4 s was the stuck place itself,
  -- the reset moved it 2 m); each further R at the same spot goes 30 m further back
  local h = nil
  local g = goodBefore(when - RESET.back * (1 + level), RESET.minBack + 30 * level)
  if g then
    h = { t = g.t, pos = g.pos, look = g.look, vel = g.vel, speed = g.speed, road = true,
          idx = R and roadNearest(g.pos, true) or nil, off = 0 }
  else
    h = histAt(when - RESET.back)
  end
  local pos, dir, before = nil, nil, crash.before > 0 and crash.before or (h and h.speed or 0)
  if R then
    local idx = (h and h.idx) or roadNearest(car.position, true)
    if h and h.off and h.off > 15 then idx = roadNearest(h.pos, true) end
    if level > 0 then idx = math.max(1, math.min(R.n, idx - R.sign * 12 * level)) end
    dir = roadDir(idx)
    local q = R.p[idx]
    local right = vec3(-dir.z, 0, dir.x)   -- AC: x east, z south, y up -> right of the heading
    local lane = math.min(1.8, math.max(0.9, R.hw[idx] * 0.45))
    pos = vec3(q.x, q.y + 0.4, q.z) + right * lane
  elseif h then
    pos = h.pos:clone()
    dir = h.look:clone()
    if h.vel:length() > 2 and h.vel:dot(h.look) < 0 then dir = -dir end   -- was reversing: still face forward
    dir.y = 0
    dir:normalize()
  end
  if not pos then return end
  lastReset.pos, lastReset.t = car.position:clone(), clock
  for k = #good, 1, -1 do                   -- (good places at the stuck spot are no good)
    if good[k].pos:distance(car.position) < 15 then table.remove(good, k) end
  end
  repairCar()
  local v = math.min(RESET.vmax, math.max(RESET.vmin, before * RESET.share))
  -- setCarPosition takes the direction the car's BACK points to (verified in game: passing the heading left the
  -- car facing backwards, car.look = -dir; that was the "drives backwards after a reset" bug)
  physics.setCarPosition(0, pos, -dir)
  physics.setCarVelocity(0, dir * v)
  local gearOk = pcall(physics.engageGear, 0, v > 11 and 2 or 1)
  crash.check = { at = clock + 0.6, dir = dir:clone(), gearOk = gearOk }
  crash.t, crash.why, crash.before, crash.roll, crash.stuck = nil, nil, 0, 0, 0
  crash.lastReset, crash.armed, crash.sinceReset = clock, false, 0
  frames = {}
  hist, histHead = {}, 0                    -- (older states are behind the new position)
  prevPos = nil
  say('Reset', string.format('%.0f km/h', v * 3.6), 1.5)
  log(auto and 'auto reset to' or 'reset to', pos, 'dir', dir, 'speed', v, 'road', R ~= nil, 'level', level)
end

------------------------------------------------------------------------------------------------ refuel
local pumps = {}
if fuelData and type(fuelData.pumps) == 'table' then
  for _, p in ipairs(fuelData.pumps) do pumps[#pumps + 1] = v3(p) end
end
-- the marked bays beside the pumps (green, painted on the track); tracks built before them: anywhere near a pump
local bays = {}
if fuelData and type(fuelData.bays) == 'table' then
  for _, b in ipairs(fuelData.bays) do bays[#bays + 1] = { p = v3(b.p), d = flat(b.d) } end
end
local REFUEL_R, REFUEL_WAIT, REFUEL_TIME = 6, 0.7, 15
local BAY_W, BAY_L, NEAR = 1.5, 3.0, 45
local fuel = { still = 0, t = nil, from = 0, inBay = nil, near = nil, done = false, glow = 0, step = 0 }
local bayMeshes = #bays > 0 and ac.findMeshes('material:fs_bay') or nil

-- the bay the car stands in, and the distance to the nearest one
local function findBay()
  local p, inside, near = car.position, nil, nil
  for _, b in ipairs(bays) do
    local rel = p - b.p
    if math.abs(rel.y) < 3 then
      local along = rel.x * b.d.x + rel.z * b.d.z
      local across = rel.x * b.d.z - rel.z * b.d.x
      local dist = math.sqrt(along * along + across * across)
      if not near or dist < near then near = dist end
      if math.abs(along) < BAY_L and math.abs(across) < BAY_W then inside = b end
    end
  end
  if #bays == 0 then
    for _, q in ipairs(pumps) do
      local dx, dz = p.x - q.x, p.z - q.z
      local dist = math.sqrt(dx * dx + dz * dz)
      if math.abs(p.y - q.y) < 4 then
        if not near or dist < near then near = dist end
        if dist < REFUEL_R then inside = q end
      end
    end
  end
  return inside, near
end

local function updateFuel(dt)
  fuel.inBay, fuel.near = nil, nil
  if not refuelOn or #pumps == 0 or car.maxFuel <= 0 then fuel.t = nil return end
  fuel.inBay, fuel.near = findBay()
  if bayMeshes and fuel.near and fuel.near < 250 then      -- (the bays pulse; steady while the tank fills)
    fuel.glow = fuel.glow + dt
    local g = fuel.t and 1.6 or (0.5 + 0.5 * math.sin(fuel.glow * 3.5)) * 0.9 + 0.15
    bayMeshes:setMaterialProperty('ksEmissive', rgb(0.10 * g, 0.75 * g, 0.28 * g))
  end
  if not fuel.inBay then fuel.done = false end
  if fuel.t then
    if car.speedKmh > 2 or not fuel.inBay then
      fuel.t, fuel.still = nil, 0
      say('Refuelling stopped', string.format('%.0f of %.0f l', car.fuel, car.maxFuel), 2)
      log('refuel stopped', car.fuel)
      return
    end
    fuel.t = fuel.t + dt
    fuel.step = fuel.step + dt
    if fuel.step > 0.25 or fuel.t >= REFUEL_TIME then      -- the level climbs with the timer
      fuel.step = 0
      physics.setCarFuel(0, math.min(fuel.from + (car.maxFuel - fuel.from) * fuel.t / REFUEL_TIME, car.maxFuel))
    end
    if fuel.t >= REFUEL_TIME then
      say('Tank full', string.format('%.0f l', car.maxFuel), 3)
      log('refuelled', fuel.from, '->', car.maxFuel)
      fuel.t, fuel.still, fuel.done = nil, 0, true         -- not again until the car has left the bay
    end
    return
  end
  if fuel.inBay and car.speedKmh < 1.0 and not fuel.done and car.fuel < car.maxFuel - 0.5 then
    fuel.still = fuel.still + dt
    if fuel.still >= REFUEL_WAIT then
      if physics.allowed() then
        fuel.t, fuel.from, fuel.step = 0, car.fuel, 0
        log('refuel start', car.fuel)
      else
        fuel.done = true
        say('Refuelling not available', 'This session does not let apps change the fuel.', 3)
      end
    end
  else
    fuel.still = 0
  end
end

------------------------------------------------------------------------------------------------ distance statistics
local STATS = DIR .. '/stats.json'
local driven, savedAt = 0, 0
local function saveStats()
  if driven < 1 then return end
  local d = readJson(STATS) or {}
  if type(d.distance) ~= 'table' then d.distance = {} end
  d.distance[track] = (tonumber(d.distance[track]) or 0) + driven
  if io.save(STATS, JSON.stringify(d)) then
    log('stats', track, d.distance[track])
    driven = 0
  else
    log('stats write failed', STATS)
  end
end
ac.onRelease(saveStats)

------------------------------------------------------------------------------------------------ update
local watch = { running = false, t = 0 }
local was = {}
local shown, age = false, 0   -- open the window by itself on irlmap tracks (first seconds only)

local function pressed(name)
  local down = ac.isKeyDown(keys[name])
  local p = down and not was[name]
  was[name] = down
  return p
end

log('start', track, 'physics', physics.allowed(), 'course', course ~= nil, 'pumps', #pumps)

-- the test tools run AC minimised and cannot press keys: same action as the reset key
ac.onSharedEvent('irlmap.reset_car', function() log('reset asked by another app'); resetCar() end)

function script.update(dt)
  dt = dt or 0
  age = age + dt
  pollLive(dt)
  if liveLog then liveLog = false; log('live settings: auto_reset', autoReset, 'auto_open', autoOpen, 'refuel', refuelOn) end
  if course and autoOpen and not shown and age < 10 then
    local w = ac.accessAppWindow('IMGUI_LUA_irlmap Timer_main')
    if w and w:valid() then
      if not w:visible() then w:setVisible(true) end
      shown = true
    end
  end
  local plain = not (ac.isKeyDown(K.Control) or ac.isKeyDown(K.Menu) or ac.isKeyDown(K.Shift))
    and not ac.getUI().wantCaptureKeyboard
  local pw, pr, pc = pressed('watch'), pressed('watch_reset'), pressed('reset_car')
  if plain then
    if pw then watch.running = not watch.running end
    if pr then watch.running, watch.t = false, 0 end
    if pc then resetCar() end
  end
  local sim = ac.getSim()
  if sim.isPaused or not car then return end
  clock = clock + dt
  if watch.running then watch.t = watch.t + dt end

  local p = car.position
  -- history, crashes
  -- re-arm only after the cool-down AND 50 m driven on the road
  if not crash.armed then
    if onRoad() then crash.sinceReset = crash.sinceReset + car.speedMs * dt end
    if clock - crash.lastReset > RESET.cooldown and crash.sinceReset > RESET.rearm then crash.armed = true; log('auto reset armed') end
  end
  if crash.check and clock >= crash.check.at then
    if car.gear <= 0 and not crash.check.again then          -- the gearbox did not take it: once more
      pcall(physics.engageGear, 0, car.speedMs > 11 and 2 or 1)
      crash.check.again, crash.check.at = true, clock + 0.4
    else
      log(string.format('after reset: look.dir %.3f gear %d speed %.1f km/h up %.2f engageGear %s', car.look:dot(crash.check.dir),
        car.gear, car.speedKmh, car.up.y, tostring(crash.check.gearOk)))
      crash.check = nil
    end
  end
  if autoReset and crash.armed and not sim.isInMainMenu then
    detectIncident(dt)
    if crash.t and clock - crash.t >= RESET.decide then
      if crash.before > 0 and onRoad() and car.up.y > 0.8 and car.speedMs > 0.6 * crash.before then
        log('incident ignored, car drives on:', crash.why)          -- a glancing hit: keep going
        crash.t, crash.why, crash.before = nil, nil, 0
      elseif #hist > 2 or #good > 0 then
        log('auto reset:', crash.why)
        resetCar(true)
      end
    end
  else
    frames = {}
  end
  histT = histT + dt
  if histT >= HIST_DT then histT = 0 record() end
  -- distance
  if prevPos then
    local step = p:distance(prevPos)
    if step < 50 then driven = driven + step end      -- (a teleport is no distance)
    if run.state == 'running' then run.dist = run.dist + step end
  end
  savedAt = savedAt + dt
  if savedAt > 30 then savedAt = 0 saveStats() end
  -- run timer
  if lines.start and prevPos then
    if crossed(lines.start, prevPos, p) then
      -- a city lap: the line ends the lap and starts the next one (70 % of it driven: short cuts do not count)
      if course.loop and run.state == 'running' and run.dist > 0.7 * (course.length or 0) then
        finishRun()
        run.state, run.t, run.dist = 'running', 0, 0
      else
        startRun()
      end
    elseif run.state == 'running' and not course.loop and crossed(lines.finish, prevPos, p) then
      finishRun()
    end
  end
  if run.state == 'running' then run.t = run.t + dt end
  prevPos = p:clone()
  updateFuel(dt)
end

------------------------------------------------------------------------------------------------ UI
local WHITE, DIM, GREEN, RED = rgbm(1, 1, 1, 1), rgbm(1, 1, 1, 0.55), rgbm(0.2, 0.85, 0.4, 1), rgbm(1, 0.35, 0.3, 1)

local function keyName(vk)
  if vk >= 0x30 and vk <= 0x5A then return string.char(vk) end
  return string.format('#%d', vk)
end

function script.fullscreenUI()
  local size = ac.getUI().windowSize
  local s = math.max(size.y / 1080, 1)      -- the same size on a 4K screen as on a 1080p one
  local cx = size.x / 2
  ui.pushDWriteFont('Segoe UI;Weight=SemiBold')
  if fuel.t or (fuel.near and fuel.near < NEAR and car.speedKmh < 60) then
    local w, h, y = 440 * s, 92 * s, size.y * 0.70
    local x0, x1 = cx - w / 2, cx + w / 2
    local full = car.fuel >= car.maxFuel - 0.5
    local left = fuel.t and math.max(math.ceil(REFUEL_TIME - fuel.t), 0)
    local title = fuel.t and 'Refuelling' or (full and 'Tank is full' or (fuel.inBay and 'Stop here to refuel' or 'Petrol station'))
    local sub = fuel.t and 'Move off to stop' or (full and 'Drive on when you are ready'
      or (fuel.inBay and '' or string.format(#bays > 0 and 'Drive into a green bay  ·  %.0f m' or 'Stop next to a pump  ·  %.0f m', fuel.near)))
    ui.drawRectFilled(vec2(x0, y), vec2(x1, y + h), rgbm(0.04, 0.045, 0.05, 0.72), 12 * s)
    ui.dwriteDrawText(title, 21 * s, vec2(x0 + 18 * s, y + 10 * s), WHITE)
    ui.dwriteDrawText(sub, 14 * s, vec2(x0 + 18 * s, y + 39 * s), DIM)
    local big = left and string.format('%d s', left) or string.format('%.0f l', car.fuel)
    local m = ui.measureDWriteText(big, 32 * s)
    ui.dwriteDrawText(big, 32 * s, vec2(x1 - 18 * s - m.x, y + 11 * s), fuel.t and GREEN or WHITE)
    local a0, a1, by = x0 + 18 * s, x1 - 18 * s, y + h - 22 * s
    ui.drawRectFilled(vec2(a0, by), vec2(a1, by + 8 * s), rgbm(1, 1, 1, 0.15), 4 * s)
    ui.drawRectFilled(vec2(a0, by), vec2(a0 + (a1 - a0) * math.min(car.fuel / car.maxFuel, 1), by + 8 * s), GREEN, 4 * s)
  end
  if banner.text and clock < banner.until_ then
    local a = math.min(1, (banner.until_ - clock) * 2)
    local tw = ui.measureDWriteText(banner.text, 30 * s)
    local sw = banner.sub and ui.measureDWriteText(banner.sub, 16 * s) or vec2(0, 0)
    local w = math.max(tw.x, sw.x) + 48 * s
    local y = size.y * 0.18
    ui.drawRectFilled(vec2(cx - w / 2, y), vec2(cx + w / 2, y + (banner.sub and 78 or 54) * s), rgbm(0, 0, 0, 0.55 * a), 12 * s)
    ui.dwriteDrawText(banner.text, 30 * s, vec2(cx - tw.x / 2, y + 8 * s), rgbm(1, 1, 1, a))
    if banner.sub then ui.dwriteDrawText(banner.sub, 16 * s, vec2(cx - sw.x / 2, y + 50 * s), rgbm(1, 1, 1, 0.75 * a)) end
  end
  ui.popDWriteFont()
end

function windowMain()
  ui.pushDWriteFont('Segoe UI')
  if course then
    local label = run.state == 'armed' and 'READY — cross the start line' or (run.state == 'running' and 'RUN' or 'FINISHED')
    ui.dwriteText(label, 12, DIM)
    ui.dwriteText(fmt(run.state == 'armed' and 0 or run.t), 34, WHITE)
    if run.state == 'running' then
      ui.dwriteText(string.format('%.1f / %.1f km', run.dist / 1000, (course.length or 0) / 1000), 13, DIM)
    elseif run.state == 'done' and run.delta then      -- (laps: the last one is shown below)
      ui.dwriteText(string.format('%+.3f s to best', run.delta), 14, run.delta <= 0 and GREEN or RED)
    else
      ui.dwriteText(' ', 13, DIM)
    end
    ui.dwriteText((course.loop and run.last and ('Last  ' .. fmt(run.last) .. '   ') or '') .. 'Best  ' .. fmt(best[key]), 14, DIM)
    if ui.button('Reset run') then run.state, run.t, run.dist = 'armed', 0, 0 end
    ui.sameLine()
  end
  if ui.button(watch.running and 'Stop watch' or 'Start watch') then watch.running = not watch.running end
  ui.sameLine()
  if ui.button('Reset watch') then watch.running, watch.t = false, 0 end
  ui.sameLine(0, 8)
  if ui.button('Settings') then
    local w = ac.accessAppWindow('IMGUI_LUA_irlmap Settings_main')
    if w and w:valid() then w:setVisible(not w:visible()) end
  end
  if car.maxFuel > 0 then
    local low = car.fuel < car.maxFuel * 0.12
    ui.dwriteText(string.format('Fuel  %.0f / %.0f l', car.fuel, car.maxFuel), 14, low and RED or DIM)
  end
  ui.dwriteText('Stopwatch  ' .. fmt(watch.t), 16, watch.running and WHITE or DIM)
  ui.dwriteText(string.format('%s start/stop · %s reset · %s reset car', keyName(keys.watch), keyName(keys.watch_reset),
    keyName(keys.reset_car)), 11, DIM)
  ui.popDWriteFont()
end
