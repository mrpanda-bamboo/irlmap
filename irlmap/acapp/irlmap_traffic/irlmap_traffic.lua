-- irlmap Traffic: traffic lights and traffic cars on irlmap tracks.
--
-- Lights: the track writes data/irlmap_traffic.json: { "junctions": { "<j>": { "cycle": 60, "offset": 12.3 } } }.
-- Each lamp has its own material tl_<j>_<group>_<colour>; group a and b alternate (Swiss order:
-- green, amber, red, red+amber, green).
--
-- Cars: the launcher starts AC with AI cars (race.ini CAR_1 ...) and writes config.json {traffic = true}.
-- The track has data/irlmap_lanes.json: two lanes (right-hand traffic, both directions), points every
-- ~4 m, a calm speed per point (limit, corners) and the stop lines along each. Each car is put on a lane
-- out of sight and driven along it (see below); cars far away (> 800 m) or at the end of their lane
-- come back out of sight near the player.

local file = ac.getTrackDataFilename('irlmap_traffic.json')
local cfg = io.fileExists(file) and JSON.parse(io.load(file)) or nil
local lamps = {}        -- { j, group, colour, meshes, state }
local GLOW = { red = rgb(9, 0.4, 0.2), amber = rgb(9, 4.5, 0.2), green = rgb(0.4, 8, 3) }
local OFF = rgb(0, 0, 0)

local function state(group, t)
  if group == 'a' then
    if t < 26 then return 'green' elseif t < 29 then return 'amber' elseif t < 59 then return 'red' end
    return 'redamber'
  end
  if t >= 30 and t < 31 then return 'redamber' elseif t >= 31 and t < 54 then return 'green'
  elseif t >= 54 and t < 57 then return 'amber' end
  return 'red'
end

local function lit(colour, s)
  return colour == s or (s == 'redamber' and (colour == 'red' or colour == 'amber'))
end

if cfg and cfg.junctions then
  for j, c in pairs(cfg.junctions) do
    for _, g in ipairs({ 'a', 'b' }) do
      for _, colour in ipairs({ 'red', 'amber', 'green' }) do
        local m = ac.findMeshes('material:tl_' .. j .. '_' .. g .. '_' .. colour)
        if m and not m:empty() then
          table.insert(lamps, { cycle = c.cycle or 60, offset = c.offset or 0, group = g, colour = colour,
                                meshes = m, on = nil })
        end
      end
    end
  end
end

local clock = 0

local function phase(j, g)
  local c = cfg and cfg.junctions and cfg.junctions[tostring(j)]
  if not c then return 'green' end
  return state(g or 'a', (clock + (c.offset or 0)) % (c.cycle or 60))
end

-- traffic cars ----------------------------------------------------------------------------------
-- AC's own AI could not be used to drive them: a CSP custom AI spline works only for a car that starts
-- on it, and every AI car moved onto one (setAICarPosition or setCarPosition) braked to a stop or crawled
-- and was sent to the pits (tested on CSP 0.2.11, practice and race). So the AI driver is parked
-- (setAINoInput) and this script moves each car along its lane every frame: position on the lane,
-- velocity along it (the wheels turn, the physics sees a moving car), front wheels steered by the
-- lane curvature. Speeds come from the lane (limit, corners) and from what is ahead: stop lines, red
-- lights, the car in front, the player.

local appCfgFile = ac.getFolder(ac.FolderID.ACApps) .. '/lua/irlmap_traffic/config.json'
local appCfg = io.fileExists(appCfgFile) and JSON.parse(io.load(appCfgFile)) or {}
local lanesFile = ac.getTrackDataFilename('irlmap_lanes.json')
local LN = appCfg.traffic and io.fileExists(lanesFile) and JSON.parse(io.load(lanesFile)) or nil

-- How many of the launched cars drive (irlmap Settings app, this session): live.json {active = n};
-- the others are parked out of sight, far away, standing still.
local LIVE = ac.getFolder(ac.FolderID.ACApps) .. '/lua/irlmap_traffic/live.json'
if io.fileExists(LIVE) then io.deleteFile(LIVE) end
local active, liveT = nil, 0
local gliding = false
local race               -- for a film: {push, kmh, gap, headway, accel, decel}: they race instead of driving calmly
local sceneId
local PARK_MIN = 900     -- m from the player for a parked car

local FAR = 800          -- m from the player: the car comes back nearer
local SPAWN_MIN, SPAWN_MAX = 260, 700
local START_MIN, START_MAX = 60, 900
local SPACING = 60       -- m between traffic cars when one is put on a lane
local ACCEL = 1.6        -- m/s2 pulling away
local DECEL = 2.2        -- m/s2 comfortable braking (planning)
local HARD = 6.5         -- m/s2 the most it brakes (someone pulls out in front)
local HEADWAY = 1.3      -- s gap to the car ahead
local GAP = 8            -- m from centre to centre when stopped behind a car
local LANE_W = 2.6       -- m: a car this close to a lane's line (sideways) is in that lane
local WHEELBASE = 2.6

local lanes = {}
if LN and LN.lanes then
  for k, l in ipairs(LN.lanes) do
    local pts, s = {}, { 0 }
    for i = 1, #l.p - 2, 3 do pts[#pts + 1] = vec3(l.p[i], l.p[i + 1], l.p[i + 2]) end
    for i = 2, #pts do s[i] = s[i - 1] + pts[i]:distance(pts[i - 1]) end
    local stops = {}
    for n, st in ipairs(l.stops or {}) do
      stops[#stops + 1] = { id = n, i = st.i + 1, kind = st.kind, j = st.j, g = st.g }
    end
    if #pts > 40 then
      lanes[#lanes + 1] = { name = l.name, pts = pts, s = s, v = l.v, stops = stops, loop = l.loop and true or false,
                            len = s[#s] }
    end
  end
end

local cars = {}          -- [car index] = state
local logLines, logT = {}, 0
local function log(s)
  logLines[#logLines + 1] = string.format('%.1f %s', clock, s)
  if #logLines > 500 then table.remove(logLines, 1) end
end
local function flushLog()
  io.save(ac.getFolder(ac.FolderID.ACApps) .. '/lua/irlmap_traffic/traffic.log', table.concat(logLines, '\n'))
end

-- index of the lane point at distance s (binary search), and the point/direction there
local function indexAt(L, s)
  local lo, hi = 1, #L.s
  while hi - lo > 1 do
    local m = math.floor((lo + hi) / 2)
    if L.s[m] <= s then lo = m else hi = m end
  end
  return lo
end

-- City laps are closed lanes (loop): distances along them wrap round.
local function wrap(L, s)
  if L.loop then return s % L.len end
  return s
end

-- metres from s0 forward to s1 along the lane (negative: behind; on a loop the shorter way round)
local function along(L, s0, s1)
  local d = s1 - s0
  if L.loop then
    d = d % L.len
    if d > L.len * 0.5 then d = d - L.len end
  end
  return d
end

local function poseAt(L, s)
  s = wrap(L, s)
  s = math.max(0, math.min(s, L.s[#L.s] - 0.01))
  local i = indexAt(L, s)
  local a, b = L.pts[i], L.pts[i + 1]
  local f = (s - L.s[i]) / math.max(L.s[i + 1] - L.s[i], 1e-3)
  local dir = (b - a):normalize()
  return a + (b - a) * f, dir, i
end

-- Smooth pose: a curve through the lane points (Catmull-Rom) carries both axles. The lane's straight pieces
-- alone turned the car in ticks, one every four metres.
local function curveAt(L, s)
  s = wrap(L, s)
  s = math.max(0, math.min(s, L.s[#L.s] - 0.01))
  local n = #L.pts
  local i = indexAt(L, s)
  local p1, p2 = L.pts[i], L.pts[i + 1]
  local p0 = i > 1 and L.pts[i - 1] or (L.loop and L.pts[n - 1] or p1)
  local p3 = i + 2 <= n and L.pts[i + 2] or (L.loop and L.pts[2] or p2)
  local h = math.max(L.s[i + 1] - L.s[i], 1e-3)
  local f = (s - L.s[i]) / h
  local h0, h3 = math.max(p1:distance(p0), 1e-3), math.max(p3:distance(p2), 1e-3)
  local m1 = (p2 - p0) * (h / (h0 + h))
  local m2 = (p3 - p1) * (h / (h + h3))
  local f2, f3 = f * f, f * f * f
  return p1 * (2 * f3 - 3 * f2 + 1) + m1 * (f3 - 2 * f2 + f) + p2 * (3 * f2 - 2 * f3) + m2 * (f3 - f2)
end

local function bodyAt(L, s)
  local r, f = curveAt(L, s - WHEELBASE * 0.5), curveAt(L, s + WHEELBASE * 0.5)
  local d = f - r
  if d:lengthSquared() < 0.01 then return poseAt(L, s) end
  return (r + f) * 0.5, d:normalize()
end

-- distance along the lane and sideways offset of a world position (search near index i0)
local function project(L, pos, i0, back, fwd)
  local best, bi = 1e18, i0
  local n = #L.pts
  for k = i0 - back, i0 + fwd do
    local i = L.loop and ((k - 1) % (n - 1) + 1) or math.max(1, math.min(n, k))
    local p = L.pts[i]
    local dx, dz = p.x - pos.x, p.z - pos.z
    local d = dx * dx + dz * dz
    if d < best then best, bi = d, i end
  end
  -- onto the lines beside that point: the points are metres apart, and measured to the point alone a car
  -- standing half in the lane seemed to be outside it (traffic brushed past the player)
  local s = L.s[bi]
  for i = math.max(1, bi - 1), math.min(n - 1, bi) do
    local a, b = L.pts[i], L.pts[i + 1]
    local ux, uz = b.x - a.x, b.z - a.z
    local f = math.max(0, math.min(1, ((pos.x - a.x) * ux + (pos.z - a.z) * uz) / math.max(ux * ux + uz * uz, 1e-6)))
    local dx, dz = a.x + ux * f - pos.x, a.z + uz * f - pos.z
    local d = dx * dx + dz * dz
    if d < best then best, s = d, L.s[i] + (L.s[i + 1] - L.s[i]) * f end
  end
  return s, math.sqrt(best), bi
end

local function visible(p)
  local sim = ac.getSim()
  local rel = p - sim.cameraPosition
  local d = rel:length()
  if d < 150 then return true end
  return d < 500 and rel:dot(sim.cameraLook) / d > 0.3
end

local function free(L, s, self)
  local p = poseAt(L, s)
  for k, st in pairs(cars) do
    if k ~= self and st.placed and ac.getCar(k).position:distance(p) < SPACING then return false end
  end
  return ac.getCar(0).position:distance(p) > 50
end

-- a lane position between dmin and dmax from the player, out of sight, away from other cars
local function pickSpot(L, self, dmin, dmax)
  local player = ac.getCar(0).position
  local cand = {}
  local last = L.s[#L.s] - (L.loop and 10 or 400)            -- (not right before the end of its lane)
  for s = 20, last, 12 do
    local p = poseAt(L, s)
    local d = p:distance(player)
    if d >= dmin and d <= dmax and not visible(p) and free(L, s, self) then cand[#cand + 1] = s end
  end
  if #cand == 0 then return nil end
  return cand[math.random(#cand)]
end

local function place(idx, st, s)
  local L = lanes[st.lane]
  st.s, st.v = s, L.v[indexAt(L, s)] / 3.6 * 0.8
  st.placed, st.stopT, st.cleared, st.waitT = true, 0, {}, 0
end

local function respawn(idx, st, why)
  if #lanes > 1 and lanes[1].loop then st.lane = math.random(#lanes) end     -- city: any of the loops
  local L = lanes[st.lane]
  local s = pickSpot(L, idx, SPAWN_MIN, SPAWN_MAX) or pickSpot(L, idx, 150, FAR)
  if not s then return false end
  place(idx, st, s)
  log(string.format('car %d respawn (%s) lane %s at %.0f m', idx, why, L.name, s))
  return true
end

local started, initT = false, 0
local function init()
  local sim = ac.getSim()
  local n = 0
  for idx = 1, sim.carsCount - 1 do
    local c = ac.getCar(idx)
    if c and c.isAIControlled then
      local lane = (idx - 1) % #lanes + 1
      physics.setAINoInput(idx, true, false)
      physics.preventAIFromRetiring(idx)
      ac.setAudioVolume(ac.AudioChannel.Tyres, 0, idx)     -- calm drivers: no tyre squeal
      cars[idx] = { lane = lane, placed = false, s = 0, v = 0, cleared = {}, stopT = 0, chk = 0, waitT = 0 }
      n = n + 1
      log(string.format('car %d %s lane %s', idx, ac.getCarID(idx), lanes[lane].name))
    end
  end
  log(string.format('traffic: %d cars, %d lanes, physics %s', n, #lanes, tostring(physics.allowed())))
end

local function approach(vt, d)
  return math.sqrt(vt * vt + 2 * (race and race.decel or DECEL) * math.max(d, 0))
end

-- target speed of a car at lane distance s (m/s) and whether it has to stand
local function target(idx, st, dt)
  local L = lanes[st.lane]
  local i0 = indexAt(L, st.s)
  local fast, most = race and race.push or 1, race and race.kmh / 3.6 or 1e9
  local GAP, HEADWAY = race and race.gap or GAP, race and race.headway or HEADWAY
  local v = math.min(most, L.v[i0] / 3.6 * fast)
  for k = 1, 60 do                              -- lane speed ahead (corners, lower limits)
    local j = i0 + k
    if L.loop then j = (j - 1) % (#L.pts - 1) + 1 elseif j > #L.pts then break end
    local d = along(L, st.s, L.s[j])
    if d > 140 then break end
    v = math.min(v, approach(math.min(most, L.v[j] / 3.6 * fast), d - 3))
  end
  if not L.loop and L.s[#L.s] - st.s < 60 then v = math.min(v, approach(0, L.s[#L.s] - st.s - 20)) end
  local hold = false
  for _, sp in ipairs(race and {} or L.stops) do               -- stop lines
    local d = along(L, st.s, L.s[sp.i]) - 3.0   -- (the car's centre stops 3 m before the line)
    if d < -6 then
      st.cleared[sp.id] = nil
    elseif d < 110 then
      local need
      if sp.kind == 'signal' then
        local ph = phase(sp.j, sp.g)
        if ph == 'red' or ph == 'redamber' then need = 0
        elseif ph == 'amber' and d > st.v * 1.6 + 2 then need = 0 end
      elseif not st.cleared[sp.id] then
        need = sp.kind == 'stop' and 0 or 4.0
        if d < 1.0 and st.v < (sp.kind == 'stop' and 0.3 or 4.5) then
          st.stopT = st.stopT + dt
          if st.stopT > (sp.kind == 'stop' and 2.0 or 0.4) then st.cleared[sp.id] = true; st.stopT = 0; need = nil end
        end
      end
      if need then
        if d <= 0.3 and need == 0 then hold = true end
        v = math.min(v, d <= 0 and need or approach(need, d))
      end
    end
  end
  -- other traffic cars in the same lane ahead
  for k, o in pairs(cars) do
    local da = o.placed and k ~= idx and o.lane == st.lane and along(L, st.s, o.s) or -1
    if da > 0 then
      local gap = da - GAP
      if gap < 120 then
        v = math.min(v, approach(o.v, gap - o.v * HEADWAY))
        if gap < 0.5 then hold = true end
      end
    end
  end
  -- cars of other lanes on this car's path (city loops meet and cross): behind one going the same way it
  -- follows, one across the path has to clear it. Of two cars that would meet, the higher number waits;
  -- after 8 s of standing the lower one goes (no deadlock).
  if L.loop then
    local here = poseAt(L, st.s)
    for k, o in pairs(cars) do
      if k ~= idx and o.placed and o.lane ~= st.lane then
        local O = lanes[o.lane]
        for step = 0, 2 do
          local op, od = poseAt(O, o.s + o.v * step * 0.9)
          if op:distance(here) < 45 and math.abs(op.y - here.y) < 3 then
            local ps, lat, pi = project(L, op, i0, 0, 10)
            local d = along(L, st.s, ps)
            if lat < 2.3 and d > 1 then
              local _, md = poseAt(L, L.s[pi])
              local same = md:dot(od)
              local gap = d - GAP
              if same > 0.6 then
                if step == 0 then
                  v = math.min(v, approach(o.v, gap - o.v * HEADWAY))
                  if gap < 0.5 then hold = true end
                end
              elseif same > -0.6 and (step == 0 or k < idx) and not (st.waitT > 8 and idx < k) then
                v = math.min(v, approach(0, gap))
                if gap < 0.5 then hold = true end
              end
            end
          end
        end
      end
    end
  end
  -- the player: in this lane ahead (any heading), or standing across it
  local pc = ac.getCar(0)
  local ps, lat = project(L, pc.position, i0, 2, 40)
  local pa = along(L, st.s, ps)
  if pa > 0 and pa < 120 and lat < LANE_W and math.abs(L.pts[indexAt(L, ps)].y - pc.position.y) < 3 then
    local _, pd = poseAt(L, ps)
    local pv = math.max(pc.velocity:dot(pd), 0)
    local gap = pa - GAP
    v = math.min(v, approach(pv, gap - pv * HEADWAY))
    if gap < 0.5 then hold = true end
  end
  return math.max(v, 0), hold
end

local WHEELS = { [0] = 'WHEEL_LF', 'WHEEL_RF', 'WHEEL_LR', 'WHEEL_RR' }
local SPIN = vec3(1, 0, 0)

-- The rims of the locked axle are turned here, in the detailed model only: in the models for farther away the wheel's
-- pieces do not sit around its axis, so they flew around the car (user feedback). Each piece keeps its own matrix and
-- is only turned when its middle lies on the axis; far away it gets that matrix back.
local RIM_FAR = 35
local TRUE_AXIS = 0.06     -- m a piece's middle may lie off the axis

local function rims(idx, st, w)
  if st.rims[w] then return st.rims[w] end
  local out = { a = 0 }
  local hubs = ac.findNodes('carRoot:' .. idx):findNodes(WHEELS[w])
  local ch = hubs:size() > 0 and hubs:at(1):getChildren() or nil
  for i = 1, ch and ch:size() or 0 do
    local c = ch:at(i)
    local lo, hi = c:findMeshes('?'):getLocalAABB()
    local m = c:getTransformationRaw()
    if m and lo and hi then
      local mid = (lo + hi) * 0.5
      if math.abs(mid.y) < TRUE_AXIS and math.abs(mid.z) < TRUE_AXIS then
        out[#out + 1] = { ref = c, mat = mat4x4.identity():set(m) }
      end
    end
  end
  st.rims[w] = out
  return out
end

local function restRims(st)
  for _, rs in pairs(st.rims or {}) do
    for _, r in ipairs(rs) do r.ref:getTransformationRaw():set(r.mat) end
  end
  st.rims = nil
end

local function turnRim(idx, st, w, angle)
  local car = ac.getCar(idx)
  if car.activeLOD ~= 0 or car.distanceToCamera > RIM_FAR then
    if st.rims then restRims(st) end
    return
  end
  st.rims = st.rims or {}
  local rs = rims(idx, st, w)
  rs.a = (rs.a + angle) % (2 * math.pi)
  for _, r in ipairs(rs) do
    r.ref:getTransformationRaw():set(r.mat)
    r.ref:rotate(SPIN, rs.a)
  end
end

-- For a film: the car is carried by its speed and turned by a pair of forces, and only put down anew when it is far off.
-- Put down every frame it lands a few centimetres before or behind its place (the physics runs beside the pictures).
local function beside(pos, dir, st)     -- (a film: metres to the right of its lane)
  return st.side and pos + vec3(-dir.z, 0, dir.x) * st.side or pos
end

local function glide(idx, st, L, dt)
  local c = ac.getCar(idx)
  if not st.glide or st.glideLane ~= st.lane then st.glide, st.glideLane, st.rest = true, st.lane, nil return false end
  local _, d0 = bodyAt(L, st.s)
  local s, off = project(L, st.side and beside(c.position, d0, { side = -st.side }) or c.position, indexAt(L, st.s), 4, 6)
  if off > 1 or math.abs(s - st.s) > 4 or dt > 0.2 then
    if off < 20 then log(string.format('film: car %d put down, off %.2f along %.2f', idx, off, s - st.s)) end
    return false
  end
  if st.put then     -- a car put down stands a little behind the place asked for (its middle is not its zero point)
    st.shift = math.max(-0.6, math.min(0.6, (st.shift or 0) + st.s - s))
    st.put = nil
  end
  st.s = s
  local pos, dir = bodyAt(L, s)
  pos = beside(pos, dir, st)
  local e = pos - c.position
  e.y = 0
  e = e - dir * e:dot(dir)
  local v = dir * st.v + e * math.min(2, st.v * 0.5)
  -- it stays on the road: a light car that hopped once flew on (nothing slowed it down on the way up)
  local above = c.position.y - pos.y
  st.rest = math.min(above, (st.rest or above) + 0.03 * dt)
  local hop, climb = above - st.rest, dir.y * st.v
  if hop > 0.4 then log(string.format('film: car %d put down, hop %.2f', idx, hop)) return false end
  v.y = hop > 0.03 and climb - hop * 6 or math.max(climb - 1.5, math.min(climb + 0.1, c.velocity.y))
  physics.setCarVelocity(idx, v)
  local look = c.look
  local _, ahead = bodyAt(L, s + st.v * 0.15)     -- (turned towards where it is a moment later: the forces lag)
  local err = ahead - look * ahead:dot(look)
  if err:length() > 0.2 or c.up.y < 0.9 then log(string.format('film: car %d put down, turned %.2f up %.2f', idx, err:length(), c.up.y)) return false end
  local rate = st.look and (look - st.look) / dt or vec3()
  st.look = look:clone()
  err.y, rate.y = 0, 0
  local f = (err * 60 - rate * 11) * (600 * math.min(dt, 0.02) / 0.003)
  physics.addForce(idx, c.position + look * 1.5, false, f, false)
  physics.addForce(idx, c.position - look * 1.5, false, -f, false)
  return true
end

local function drive(idx, st, dt)
  local L = lanes[st.lane]
  local vt, hold = target(idx, st, dt)
  if hold then vt = 0 end
  if vt > st.v then st.v = math.min(vt, st.v + (race and race.accel or ACCEL) * dt)
  else
    -- brake at what it takes to reach vt by the time the planned decel would, never harder than HARD
    st.v = math.max(vt, st.v - math.max(DECEL, math.min(HARD, (st.v - vt) * 2.0)) * dt)
  end
  st.s = wrap(L, st.s + st.v * dt)
  local pos, dir = bodyAt(L, st.s)
  pos = beside(pos, dir, st)
  if not (gliding and glide(idx, st, L, dt)) then
    st.look, st.put = nil, gliding
    physics.setCarPosition(idx, pos + dir * (gliding and st.shift or 0) + vec3(0, 0.05, 0), -dir)   -- takes the direction the car's back points to
    physics.setCarVelocity(idx, dir * st.v)
  end
  if ac.getCar(idx).gear ~= 0 then physics.engageGear(idx, 0) end     -- (in gear the idling engine held the driven wheels)
  -- the wheels roll at the car's speed (put down anew every frame they slid: screeching tyres)
  -- AC keeps the brake of a car without input half on: the axle without drive stays locked whatever is set (its tyres
  -- carry next to nothing: no smoke, no marks), so its rims are turned here
  local c0 = ac.getCar(idx)
  for w = 0, 3 do
    local wh = c0.wheels[w]
    local want = st.v / (wh.tyreRadius > 0.1 and wh.tyreRadius or 0.32)
    physics.setWheelAngularVelocity(idx, w, want)
    if want > 3 and math.abs(wh.angularSpeed) < want * 0.3 then
      turnRim(idx, st, w, want * dt)
    end
  end
  -- front wheels follow the curvature of the lane a few metres ahead, turned gently
  local _, d2 = bodyAt(L, st.s + 4)
  local turn = dir:clone():cross(d2).y
  local want = math.max(-1, math.min(1, -turn * WHEELBASE / 4 * 2.2))
  st.steer = (st.steer or 0) + (want - (st.steer or 0)) * math.min(1, dt * 6)
  physics.overrideSteering(idx, st.steer)
  st.waiting = hold or vt < 1
  st.waitT = st.waiting and st.waitT + dt or 0

  st.chk = st.chk + dt
  if st.chk < 0.5 then return end
  st.chk = 0
  local c = ac.getCar(idx)
  local far = c.position:distance(ac.getCar(0).position)
  local hidden = not visible(c.position)
  if far > FAR and not gliding then respawn(idx, st, 'far')
  elseif not L.loop and L.s[#L.s] - st.s < 40 and (hidden or st.waitT > 6) then respawn(idx, st, 'lane end')
  elseif st.waitT > 90 and hidden then respawn(idx, st, 'waited too long')
  end
end

local function updateCars(dt)
  if #lanes == 0 then return end
  if not started then
    initT = initT + dt
    if initT > 1.0 and physics.allowed() then
      started = true
      init()
    end
    return
  end
  liveT = liveT + dt
  if liveT > 0.5 then
    liveT = 0
    if io.fileExists(LIVE) then
      local ok, d = pcall(JSON.parse, io.load(LIVE))
      if ok and type(d) == 'table' and tonumber(d.active) then active = tonumber(d.active) end
      -- a test or film puts cars at given places, once per id: {scene = {id, cars = {{lane, s}, ...}}}
      if ok and type(d) == 'table' and d.scene and d.scene.id ~= sceneId then
        sceneId = d.scene.id
        gliding = d.scene.glide and true or false
        race = d.scene.race
        if gliding then for q in pairs(cars) do physics.setGripDecrease(q, ac.Wheel.All, 0.97) end end
        for k, q in ipairs(d.scene.cars) do
          if cars[k] and lanes[q[1]] then cars[k].lane, cars[k].side = q[1], q[4] place(k, cars[k], q[2] % lanes[q[1]].len) end
        end
      end
    end
  end
  local rank = 0
  local order = {}
  for idx in pairs(cars) do order[#order + 1] = idx end
  table.sort(order)
  for _, idx in ipairs(order) do
    local st = cars[idx]
    rank = rank + 1
    if active and rank > active then
      -- parked: a far lane spot nobody sees, held still
      local c = ac.getCar(idx)
      if not st.parkPos or (clock > (st.parkChk or 0) and
          (c.position:distance(ac.getCar(0).position) < PARK_MIN * 0.6 or visible(c.position))) then
        st.parkChk = clock + 1
        local L = lanes[st.lane]
        local s = pickSpot(L, idx, PARK_MIN, 1e9) or pickSpot(L, idx, 300, 1e9)
        if s then
          local p, dir = poseAt(L, s)
          st.parkPos, st.parkDir = p, dir
          log(string.format('car %d parked at %.0f m', idx, s))
        end
      end
      if st.parkPos then
        if st.roll then st.roll = false physics.setAINoInput(idx, true, false) end
        physics.setCarPosition(idx, st.parkPos + vec3(0, 0.05, 0), -st.parkDir)
        physics.setCarVelocity(idx, vec3(0, 0, 0))
      end
      st.placed, st.parked = false, true
    elseif st.parked then
      st.parked, st.parkPos, st.tryAt = false, nil, 0     -- back into traffic: placed out of sight below
    elseif not st.placed then
      if clock > (st.tryAt or 0) then
        local s = pickSpot(lanes[st.lane], idx, START_MIN, START_MAX)
        if s then
          place(idx, st, s)
          log(string.format('car %d placed lane %s at %.0f m', idx, lanes[st.lane].name, s))
        else
          st.tryAt = clock + 1
        end
      end
    elseif dt > 0 then
      drive(idx, st, dt)
    end
  end
  logT = logT + dt
  if logT > 2 then
    logT = 0
    local parts = {}
    local player = ac.getCar(0).position
    for idx, st in pairs(cars) do
      local c = ac.getCar(idx)
      parts[#parts + 1] = string.format('%d:%s%.0f/%.0fkmh/%.0fm%s', idx, lanes[st.lane].name:sub(1, 1), st.s,
        st.v * 3.6, c.position:distance(player), st.waiting and 'w' or '')
    end
    log('cars ' .. table.concat(parts, ' '))
    flushLog()
  end
end

function script.update(dt)
  dt = dt or 0
  clock = clock + dt
  for _, l in ipairs(lamps) do
    local t = (clock + l.offset) % l.cycle
    local on = lit(l.colour, state(l.group, t))
    if on ~= l.on then
      l.meshes:setMaterialProperty('ksEmissive', on and GLOW[l.colour] or OFF)
      l.on = on
    end
  end
  updateCars(dt)
end
