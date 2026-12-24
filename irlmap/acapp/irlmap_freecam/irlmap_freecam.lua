-- irlmap Free Camera: fly freely around the track.
-- F toggles (no modifier: Ctrl is often bound to gear down). WASD moves, Q/E down/up, hold the right mouse button to look around,
-- Shift = fast, Alt = slow, mouse wheel changes the base speed.

local K = ac.KeyIndex
local settings = ac.storage({ speed = 30, sensitivity = 0.0035, fov = 62 })

local cam = nil
local pos = vec3()
local yaw, pitch = 0, 0
local wasToggle = false
local hold = nil   -- car controls override: while the camera flies the car ignores every input
local toggleKey = K.F
do   -- key chosen in the launcher (Settings > Controls & VR), config.json next to this script
  local f = ac.dirname() .. '/config.json'
  if io.fileExists(f) then
    local ok, data = pcall(JSON.parse, io.load(f))
    if ok and type(data) == 'table' and tonumber(data.key) then toggleKey = tonumber(data.key) end
  end
end

local holdGear = 0
-- While the camera flies the car takes no input at all: AC's own control lock (gas, brake, steering,
-- clutch, gear changes) where the session lets apps touch physics, and on top of it the controls
-- override: steering held straight, clutch open, brake and handbrake on, the gear kept. (The override
-- alone cannot cut the throttle: its gas is the maximum of the user's and ours; the open clutch and the
-- brakes keep the car still then.)
local function holdCar()
  if physics.allowed() then
    physics.lockUserControlsFor(0.3)
    physics.lockUserGearboxFor(0.3)
  end
  hold = hold or ac.overrideCarControls(0)
  if not hold then return end
  hold.gas, hold.steer, hold.clutch = 0, 0, 0
  hold.brake, hold.handbrake = 1, 1
  hold.gearUp, hold.gearDown = false, false
  hold.requestedGearIndex = holdGear
end

local function releaseCar()
  if physics.allowed() then
    physics.lockUserControlsFor(0)
    physics.lockUserGearboxFor(0)
  end
  if hold then
    hold.steer, hold.clutch, hold.brake, hold.handbrake, hold.gas = math.huge, 1, 0, 0, 0
    hold.requestedGearIndex = 0
  end
end

local function clamp(v, lo, hi) return math.max(lo, math.min(hi, v)) end
local function down(k) return ac.isKeyDown(k) end

local function enable()
  local c, err = ac.grabCamera('irlmap free camera')
  if not c then
    ac.setMessage('Free camera unavailable', err or 'Another script controls the camera.', nil, 3)
    return
  end
  cam = c
  local car = ac.getCar(0)
  holdGear = car and car.gear > 0 and car.gear or 0   -- 0 = keep (reverse/neutral cannot be pinned)
  local t = cam.transformOriginal
  pos = t.position:clone()
  local look = t.look
  yaw = math.atan2(look.x, look.z)
  pitch = math.asin(clamp(look.y, -1, 1))
  ac.setMessage('Free camera on', 'WASD move · Q/E down/up · right mouse look · Shift fast · F back to the car', nil, 5)
end

local function disable()
  if cam then cam:dispose() end
  cam = nil
  releaseCar()   -- give the car back
end

function script.update(dt)
  local plain = not (down(K.Control) or down(K.Menu) or down(K.Shift)) and not ac.getUI().wantCaptureKeyboard
  local toggle = plain and down(toggleKey)
  if toggle and not wasToggle then
    if cam then disable() else enable() end
  end
  wasToggle = toggle
  if not cam then return end
  if not cam:active() then disable() return end
  holdCar()
  if not dt or dt <= 0 or dt > 0.1 then dt = 1 / 60 end   -- also smooth while the game is paused

  local ui = ac.getUI()
  if ui.isMouseRightKeyDown and not ui.wantCaptureMouse then
    yaw = yaw - ui.mouseDelta.x * settings.sensitivity
    pitch = clamp(pitch - ui.mouseDelta.y * settings.sensitivity, -1.55, 1.55)
  end
  if ui.mouseWheel ~= 0 and not ui.wantCaptureMouse then
    settings.speed = clamp(settings.speed * 1.15 ^ ui.mouseWheel, 2, 400)
  end

  local look = vec3(math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch))
  local right = vec3(-math.cos(yaw), 0, math.sin(yaw))
  local f = (down(K.W) and 1 or 0) - (down(K.S) and 1 or 0)
  local r = (down(K.D) and 1 or 0) - (down(K.A) and 1 or 0)
  local u = (down(K.E) and 1 or 0) - (down(K.Q) and 1 or 0)
  local speed = settings.speed * (down(K.Shift) and 4 or 1) * (down(K.Menu) and 0.25 or 1)
  pos = pos + (look * f + right * r + vec3(0, u, 0)) * (speed * dt)

  cam.transform.position = pos
  cam.transform.look = look
  cam.transform.up = vec3(0, 1, 0)
  cam.fov = settings.fov
end

function windowMain()
  ui.textWrapped('The free camera key (F unless changed in the launcher) toggles it; the car takes no input meanwhile.')
  ui.textWrapped('WASD move · Q/E down/up · hold right mouse to look · Shift fast · Alt slow · wheel = speed')
  ui.separator()
  settings.speed = ui.slider('##speed', settings.speed, 2, 400, 'Speed: %.0f m/s', 2)
  settings.fov = ui.slider('##fov', settings.fov, 20, 100, 'Field of view: %.0f°')
  settings.sensitivity = ui.slider('##sens', settings.sensitivity, 0.001, 0.01, 'Mouse: %.4f')
  if ui.button(cam and 'Back to the car' or 'Start free camera') then
    if cam then disable() else enable() end
  end
end
