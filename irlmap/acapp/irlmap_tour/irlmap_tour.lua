-- irlmap Photo Tour: when the launcher leaves irlmap_tour.json in the track folder, fly the
-- camera to each listed spot, take a screenshot, then (optionally) quit the game.
-- File: { "out": "C:/.../shots", "quit": true, "shots": [ { "name": "s01", "pos": [x,y,z], "look": [x,y,z], "fov": 60, "settle": 0.05 } ] }

local file = ac.getFolder(ac.FolderID.ContentTracks) .. '/' .. ac.getTrackID() .. '/irlmap_tour.json'
local tour = io.fileExists(file) and JSON.parse(io.load(file)) or nil
local cam, index, wait, busy, started, drawn = nil, 0, 0, false, 0, 0
local SETTLE = 2.5   -- seconds per spot, so textures and LODs stream in

local function finish()
  if cam then cam:dispose() end
  cam = nil
  io.save(tour.out .. '/done.txt', tostring(index))
  if tour.quit then ac.shutdownAssettoCorsa() end
  tour = nil
end

local function place(s)
  cam.transform.position = vec3(s.pos[1], s.pos[2], s.pos[3])
  cam.transform.look = vec3(s.look[1], s.look[2], s.look[3]):normalize()
  cam.transform.up = vec3(0, 1, 0)
  cam.fov = s.fov or 60
end

function script.update(dt)
  if not tour then return end
  started = started + (dt or 0)
  if started < 6 then return end                  -- let the track finish loading
  if not cam then
    cam = ac.grabCamera('irlmap photo tour')
    if not cam then return end
    index, wait = 1, 0
    place(tour.shots[1])
  end
  if busy or ac.getSim().isMakingScreenshot then return end
  wait = wait + (dt or 0)
  local settle = tour.shots[index].settle or SETTLE
  drawn = drawn + 1
  if wait < settle or drawn < 3 then
    place(tour.shots[index])
    return
  end
  busy, drawn = true, 0
  local s = tour.shots[index]
  ac.makeScreenshot(tour.out .. '/' .. s.name .. '.jpg', ac.ScreenshotFormat.JPG, function(err)
    busy = false
    if err then io.save(tour.out .. '/' .. s.name .. '.error.txt', tostring(err)) end
    index, wait = index + 1, 0
    if tour.shots[index] then place(tour.shots[index]) end
    if index > #tour.shots then finish() end
  end)
end
