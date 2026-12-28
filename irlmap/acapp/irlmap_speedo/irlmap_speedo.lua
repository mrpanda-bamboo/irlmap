-- irlmap Speedometer: speed, gear, RPM arc or LED bar and a shift light.
-- Settings come from config.json next to this script (written by the launcher before each start):
--   enabled, fuel, style ('dial' | 'digital'), scale, opacity, rpm, shift_light, gear, mph.
-- Draws only into its own window, so it works on the monitor and in VR alike.

local cfg = { enabled = true, style = 'dial', scale = 1.0, opacity = 0.85, rpm = true, shift_light = true,
  gear = true, mph = false, fuel = true }
do
  local f = ac.dirname() .. '/config.json'
  if io.fileExists(f) then
    local ok, data = pcall(JSON.parse, io.load(f))
    if ok and type(data) == 'table' then
      for k, v in pairs(data) do cfg[k] = v end
    end
  end
end

-- live changes from the in-game irlmap Settings app (apps/lua/irlmap_options/live.json)
local LIVE, liveText, liveT, again = ac.dirname() .. '/../irlmap_options/live.json', nil, 0, false
local placed
local function pollLive(dt)
  liveT = liveT + dt
  if liveT < 0.5 then return end
  liveT = 0
  if not io.fileExists(LIVE) then return end
  local text = io.load(LIVE)
  if text == liveText then return end
  local first = liveText == nil
  liveText = text
  local ok, data = pcall(JSON.parse, text)
  local conf = ok and type(data) == 'table' and type(data.hud) == 'table' and data.hud.speedo
  if type(conf) ~= 'table' then return end
  local resize = conf.style ~= cfg.style or conf.scale ~= cfg.scale or conf.enabled ~= cfg.enabled
  for k, v in pairs(conf) do cfg[k] = v end
  if not first or resize then again = true; placed = false end
end

local BASE = { dial = vec2(340, 340), digital = vec2(430, 156) }
local store = ac.storage({ applied = '' })
local car = ac.getCar(0)
local age = 0
placed = false
local seenMax = 0
local flash = 0
local smooth = 0
local O = vec2()   -- top left of the content area (below the title bar)

local function rpmMax()
  if car.rpmLimiter and car.rpmLimiter > 1000 then return car.rpmLimiter end
  seenMax = math.max(seenMax, car.rpm)
  return math.max(7000, math.ceil(seenMax / 1000) * 1000)
end

local function overlapsTimer(w)
  local t = ac.accessAppWindow('IMGUI_LUA_irlmap Timer_main')
  if not (t and t:valid() and t:visible()) then return false end
  local a, as, b, bs = w:position(), w:size(), t:position(), t:size()
  if a.x > 1e6 or b.x > 1e6 then return false end   -- (no position yet in the first frames)
  return a.x < b.x + bs.x and b.x < a.x + as.x and a.y < b.y + bs.y and b.y < a.y + as.y
end

local check = 0
function script.update(dt)
  dt = dt or 0
  age = age + dt
  check = check + dt
  pollLive(dt)
  local w = ac.accessAppWindow('IMGUI_LUA_irlmap Speedometer_main')
  if w and w:valid() then
    if not placed and (age < 10 or again) then
      again = false
      if not cfg.enabled then
        if w:visible() then w:setVisible(false) end
        placed = true
      else
        if not w:visible() then w:setVisible(true) end
        -- size from the launcher, applied once per new setting so the user can still resize in game
        local key = cfg.style .. '@' .. tostring(cfg.scale) .. '@2'
        if store.applied ~= key then
          w:resize(BASE[cfg.style] or BASE.dial) -- base first: scale is relative to it
          w:resize((BASE[cfg.style] or BASE.dial) * cfg.scale)
          store.applied = key
        end
        placed = true
      end
    end
    -- AC opens new windows top left, on top of the timer (and sometimes puts them back there a few
    -- seconds later): whenever the two overlap and nothing is being dragged, move to the lower right
    if cfg.enabled and check > 0.5 then
      check = 0
      if w:visible() and not ac.getUI().isMouseLeftKeyDown and overlapsTimer(w) then
        local u = ac.getUI()
        w:move(vec2(math.floor(u.windowSize.x * 0.70), math.floor(u.windowSize.y * 0.70)))
      end
    end
  end
  if car then
    smooth = smooth + (car.rpm - smooth) * math.min(1, dt * 18)
    flash = flash + dt
  end
end

local function gearText()
  if car.gear < 0 then return 'R' end
  if car.gear == 0 then return 'N' end
  return tostring(car.gear)
end

local function colours(f, limit)
  local a = cfg.opacity
  local shift = cfg.shift_light and f >= 0.94
  local blink = shift and (math.floor(flash * 12) % 2 == 0)
  return {
    bg = rgbm(0.04, 0.045, 0.05, 0.62 * a),
    track = rgbm(1, 1, 1, 0.12 * a),
    white = rgbm(1, 1, 1, a),
    dim = rgbm(1, 1, 1, 0.5 * a),
    bar = f >= 0.94 and rgbm(1, 0.22, 0.2, a) or (f >= 0.82 and rgbm(1, 0.62, 0.1, a) or rgbm(0.93, 0.95, 1, a)),
    shift = blink and rgbm(1, 0.15, 0.15, a) or nil,
    blue = rgbm(0.2, 0.55, 1, a),
  }
end

local function speedValue()
  local v = car.speedKmh
  if cfg.mph then v = v / 1.609344 end
  return math.floor(v + 0.5), cfg.mph and 'mph' or 'km/h'
end

local function text(str, size, centre, col)
  local m = ui.measureDWriteText(str, size)
  ui.dwriteDrawText(str, size, centre - m * 0.5, col)
end

-- fuel level: a bar with the litres beside it, orange and blinking when it runs low
local function fuelBar(p, w, h, size)
  if not cfg.fuel or not (car.maxFuel > 0) then return end
  local f = math.min(1, math.max(0, car.fuel / car.maxFuel))
  local a = cfg.opacity
  local low = f < 0.12
  local c = low and rgbm(1, 0.5, 0.1, (math.floor(flash * 2) % 2 == 0) and a or 0.45 * a) or rgbm(0.35, 0.85, 0.5, a)
  ui.drawRectFilled(p, p + vec2(w, h), rgbm(1, 1, 1, 0.14 * a), h / 2)
  if f > 0.01 then ui.drawRectFilled(p, p + vec2(math.max(w * f, h), h), c, h / 2) end
  text(string.format('Fuel %.0f l', car.fuel), size, p + vec2(w / 2, h + size * 0.75), low and c or rgbm(1, 1, 1, 0.6 * a))
end

local function dial(size)
  local s = math.min(size.x, size.y)
  local c = O + vec2(size.x / 2, size.y / 2)
  local r = s * 0.44
  local limit = rpmMax()
  local f = math.min(1, math.max(0, smooth / limit))
  local col = colours(f, limit)
  local a0, sweep = math.pi * 0.75, math.pi * 1.5
  ui.drawCircleFilled(c, r * 1.08, col.bg, 64)
  if col.shift then ui.drawCircle(c, r * 1.08, col.shift, 64, s * 0.025) end
  if cfg.rpm then
    local th = s * 0.045
    ui.pathClear()
    ui.pathArcTo(c, r * 0.94, a0, a0 + sweep, 64)
    ui.pathStroke(col.track, false, th)
    if f > 0.002 then
      ui.pathClear()
      ui.pathArcTo(c, r * 0.94, a0, a0 + sweep * f, 64)
      ui.pathStroke(col.bar, false, th)
    end
    -- ticks every 1000 rpm, numbers in thousands
    local n = math.floor(limit / 1000)
    for i = 0, n do
      local a = a0 + sweep * (i * 1000 / limit)
      local d = vec2(math.cos(a), math.sin(a))
      ui.drawLine(c + d * r * 0.80, c + d * r * 0.86, i * 1000 >= limit * 0.85 and col.bar or col.dim, s * 0.008)
      if n <= 12 or i % 2 == 0 then text(tostring(i), s * 0.05, c + d * r * 0.70, col.dim) end
    end
  end
  local v, unit = speedValue()
  text(tostring(v), s * 0.22, c - vec2(0, s * 0.03), col.white)
  text(unit, s * 0.06, c + vec2(0, s * 0.1), col.dim)
  if cfg.gear then
    local gc = c + vec2(0, s * 0.26)
    ui.drawRectFilled(gc - vec2(s * 0.07, s * 0.065), gc + vec2(s * 0.07, s * 0.065), rgbm(1, 1, 1, 0.1 * cfg.opacity), s * 0.02)
    text(gearText(), s * 0.1, gc, col.shift or col.white)
  end
  fuelBar(c + vec2(-s * 0.13, s * 0.355), s * 0.26, s * 0.018, s * 0.045)
end

local function digital(size)
  local w, h = size.x, size.y
  local limit = rpmMax()
  local f = math.min(1, math.max(0, smooth / limit))
  local col = colours(f, limit)
  ui.drawRectFilled(O, O + size, col.bg, h * 0.14)
  local top = h * 0.1
  if cfg.rpm then
    -- LED strip: green, then orange, then red, all blue when it is time to shift
    local n, pad = 15, w * 0.05
    local cw = (w - pad * 2) / n
    for i = 0, n - 1 do
      local on = f >= (i + 1) / n * 0.98
      local base = i < 6 and rgbm(0.2, 0.85, 0.35, 1) or (i < 11 and rgbm(1, 0.6, 0.1, 1) or rgbm(1, 0.2, 0.2, 1))
      if col.shift then base = col.blue end
      local c = on and rgbm(base.r, base.g, base.b, cfg.opacity) or rgbm(1, 1, 1, 0.08 * cfg.opacity)
      local x = pad + i * cw
      ui.drawRectFilled(O + vec2(x + cw * 0.12, top), O + vec2(x + cw * 0.88, top + h * 0.12), c, h * 0.03)
    end
    top = top + h * 0.12
  end
  local mid = top + (h - top) * 0.5
  if cfg.gear then
    text(gearText(), (h - top) * 0.7, O + vec2(w * 0.2, mid), col.shift or col.white)
  end
  local v, unit = speedValue()
  text(tostring(v), (h - top) * 0.62, O + vec2(w * (cfg.gear and 0.6 or 0.45), mid - h * 0.02), col.white)
  text(unit, h * 0.1, O + vec2(w * (cfg.gear and 0.88 or 0.82), mid + h * 0.12), col.dim)
  fuelBar(O + vec2(w * 0.09, h * 0.82), w * 0.22, h * 0.035, h * 0.085)
  if cfg.rpm then
    text(string.format('%d rpm', math.floor(smooth / 50 + 0.5) * 50), h * 0.09, O + vec2(w * 0.6, h - h * 0.1), col.dim)
  end
end

function windowMain()
  if not car then return end
  O = ui.getCursor()
  local size = ui.availableSpace()
  ui.pushDWriteFont('Segoe UI;Weight=SemiBold')
  if cfg.style == 'digital' then digital(size) else dial(size) end
  ui.popDWriteFont()
end
