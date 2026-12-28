-- irlmap Settings: the irlmap options that matter while driving, changed live in the game.
-- * Auto reset, refuelling, the timer window opening by itself (irlmap Timer) and the speedometer
--   (on/off, dial or digital, size, opacity) are written to live.json next to this script; the other irlmap
--   apps read that file twice a second and apply it at once (written only on a change made here). The launcher takes live.json over into its own
--   settings at its next start of a drive, so the choice stays.
-- * Headlights, brightness (exposure) and time of day are this session only (CSP calls).
-- Opened from the CSP apps bar or with the "Settings" button in the irlmap Timer window.

local DIR = ac.dirname()
local LIVE = DIR .. '/live.json'

local function readJson(path)
  if not io.fileExists(path) then return nil end
  local ok, data = pcall(JSON.parse, io.load(path))
  if ok and type(data) == 'table' then return data end
  return nil
end

-- starting values: what the launcher wrote for the apps (their config.json), then live.json on top
local hudCfg = readJson(DIR .. '/../irlmap_hud/config.json') or {}
local speedoCfg = readJson(DIR .. '/../irlmap_speedo/config.json') or {}
local trafficCfg = readJson(DIR .. '/../irlmap_traffic/config.json') or {}
local nextTraffic = trafficCfg.level or (trafficCfg.traffic and 'normal' or 'off')
local S = {
  timer = { auto_reset = hudCfg.auto_reset ~= false, auto_open = hudCfg.auto_open ~= false, refuel = hudCfg.refuel ~= false },
  speedo = { enabled = speedoCfg.enabled ~= false, style = speedoCfg.style or 'dial', scale = tonumber(speedoCfg.scale) or 1.0,
             opacity = tonumber(speedoCfg.opacity) or 0.85 },
}
-- (no live.json overlay at start: the launcher took any earlier one over and wrote config.json from it)
if io.fileExists(LIVE) then io.deleteFile(LIVE) end

local session = { headlights = false, exposure = 1.0, offset = 0 }

local function save()
  io.save(LIVE, JSON.stringify({ hud = S, traffic = nextTraffic, saved = os.time() }))
end
-- live.json is written only when something is changed here, so a drive started with other values (tests,
-- another launcher setting) never flows back into the launcher's settings

local DIM = rgbm(1, 1, 1, 0.55)

local function section(title)
  ui.offsetCursorY(6)
  ui.pushFont(ui.Font.Small)
  ui.textColored(title:upper(), DIM)
  ui.popFont()
  ui.separator()
end

local function toggle(label, tbl, key, help)
  if ui.checkbox(label, tbl[key]) then
    tbl[key] = not tbl[key]
    save()
  end
  if help and ui.itemHovered() then ui.setTooltip(help) end
end

local function timeText()
  local sim = ac.getSim()
  return string.format('%02d:%02d', sim.timeHours or 0, sim.timeMinutes or 0)
end

function windowMain(dt)
  ui.pushItemWidth(ui.availableSpaceX())

  section('Driving')
  toggle('Automatic reset after a crash', S.timer, 'auto_reset',
    'Back on the road after a real crash, a rollover or when stuck far off the road. R resets by hand any time.')
  toggle('Refuel at petrol stations', S.timer, 'refuel', 'Drive into a green bay beside the pumps and stop: the tank is full after 15 s.')
  toggle('Open the timer window by itself', S.timer, 'auto_open')
  local w = ac.accessAppWindow('IMGUI_LUA_irlmap Timer_main')
  if w and w:valid() then
    local vis = w:visible()
    if ui.checkbox('Timer window', vis) then w:setVisible(not vis) end
  end

  section('Speedometer')
  toggle('Show speedometer', S.speedo, 'enabled')
  if ui.radioButton('Dial', S.speedo.style == 'dial') then S.speedo.style = 'dial'; save() end
  ui.sameLine(0, 16)
  if ui.radioButton('Digital', S.speedo.style == 'digital') then S.speedo.style = 'digital'; save() end
  local v, changed = ui.slider('##scale', S.speedo.scale, 0.5, 2.0, 'Size: %.2f')
  if changed then S.speedo.scale = math.floor(v * 20 + 0.5) / 20; save() end
  v, changed = ui.slider('##opacity', S.speedo.opacity, 0.2, 1.0, 'Opacity: %.2f')
  if changed then S.speedo.opacity = math.floor(v * 20 + 0.5) / 20; save() end

  section('Traffic')
  local total = 0
  local sim = ac.getSim()
  for idx = 1, sim.carsCount - 1 do
    local c = ac.getCar(idx)
    if c and c.isAIControlled then total = total + 1 end
  end
  ui.text('Next drive:')
  for _, lv in ipairs({ 'off', 'light', 'normal', 'heavy' }) do
    ui.sameLine(0, 10)
    if ui.radioButton(lv:sub(1, 1):upper() .. lv:sub(2) .. '##next', nextTraffic == lv) then nextTraffic = lv; save() end
  end
  if ui.itemHovered() then ui.setTooltip('Kept for the next drive (cars are chosen when Assetto Corsa starts).') end
  if total == 0 then
    ui.textColored('No traffic in this drive.', DIM)
  else
    session.traffic = session.traffic or total
    local n, ch = ui.slider('##traffic', session.traffic, 0, total, 'Cars on the road: %.0f of ' .. total)
    if ch then
      session.traffic = math.floor(n + 0.5)
      io.save(DIR .. '/../irlmap_traffic/live.json', JSON.stringify({ active = session.traffic }))
    end
  end

  section('Light')
  if ui.checkbox('Headlights', session.headlights) then
    session.headlights = not session.headlights
    ac.setHeadlights(session.headlights)
  end
  v, changed = ui.slider('##exposure', session.exposure, 0.5, 1.8, 'Brightness: %.2f')
  if changed then
    session.exposure = v
    ac.setExposureMultiplier(v)
  end

  section('Time of day')
  ui.text('Now ' .. timeText())
  for _, h in ipairs({ -3, -1, 1, 3 }) do
    if ui.button((h > 0 and '+' or '') .. h .. ' h', vec2((ui.availableSpaceX() - 24) / 4, 0)) then
      ac.setWeatherTimeOffset(h * 3600, true)
      session.offset = session.offset + h
    end
    if h ~= 3 then ui.sameLine(0, 8) end
  end
  ui.popItemWidth()
  ui.offsetCursorY(8)
  ui.textColored('Driving options and the speedometer are kept for the next drive. Traffic, light and time are for this session.', DIM)
end
