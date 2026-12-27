-- irlmap Weather: rain and snow around the camera and wet asphalt on irlmap tracks.
-- The free Custom Shaders Patch has no rain module; sky, clouds, thunder and sound come from its weather script
-- (race.ini, written by the launcher), the drops and the wet road from here. config.json: { rain, snow, wet } 0..1.

local track = ac.getFolder(ac.FolderID.ContentTracks) .. '/' .. ac.getTrackID()
if not io.fileExists(track .. '/irlmap.json') then return end
local here = ac.getFolder(ac.FolderID.ACApps) .. '/lua/irlmap_weather'
local cfg = io.fileExists(here .. '/config.json') and JSON.parse(io.load(here .. '/config.json')) or {}
local rain, snow, wet = cfg.rain or 0, cfg.snow or 0, cfg.wet or 0
if ac.isModuleActive(ac.CSPModuleID.RainFX) then return end      -- (a patch with its own rain does it better)

-- wet asphalt: darker, smooth, mirrors the sky at flat angles
if wet > 0 then
  local function wetten(filter, dark, spec, exp, mirror)
    local m = ac.findMeshes(filter)
    if m:size() == 0 then return end
    m:setMaterialProperty('ksDiffuse', 0.32 * dark)
    m:setMaterialProperty('ksAmbient', 0.32 * dark)
    m:setMaterialProperty('ksSpecular', spec)
    m:setMaterialProperty('ksSpecularEXP', exp)
    m:setMaterialProperty('fresnelC', 0.02 + 0.03 * mirror)
    m:setMaterialProperty('fresnelEXP', 4)
    m:setMaterialProperty('fresnelMaxLevel', 0.1 + 0.5 * mirror)
    m:setMaterialTexture('txMaps', rgbm(0.8, 0.9, mirror, 1))      -- (dry asphalt has no mirror in its map)
  end
  local k = 1 - 0.2 * wet
  if snow == 0 then
    wetten('{ material:road_? & ! material:road_gravel, material:pave_? }', k, 0.12 + 0.5 * wet, 25 + 120 * wet, wet)
  end
end

if rain <= 0 and snow <= 0 then return end

-- Drops: streaks on cylinders around the camera, hidden behind whatever is nearer than the cylinder. Under a bridge,
-- in a tunnel or a car park nothing falls (rays upwards).
local open, fall, sideways = 1, 0, 0
local UP = vec3(0, 1, 0)
local pass = {
  blendMode = render.BlendMode.AlphaBlend,
  depthMode = render.DepthMode.Off,
  async = true,
  cacheKey = 3,
  textures = {},
  values = { gFall = 0, gAmount = 0, gSnow = snow > 0 and 1 or 0, gSide = 0, gCamY = 0 },
  shader = [[
    float hash(float2 p) { return frac(sin(dot(p, float2(127.1, 311.7))) * 43758.5453); }
    float4 main(PS_IN pin) {
      float depth = pin.GetDepth();
      float4 p = mul(float4(pin.Tex, depth, 1), gTexToCamera);
      p.xyz /= p.w;
      float dist = depth == 1 ? 1e4 : length(p.xyz);
      float3 d = normalize(p.xyz);
      float flat_ = max(length(d.xz), 1e-3);
      float ang = atan2(d.x, d.z) / 6.2831853;
      float a = 0;
      [unroll]
      for (int i = 0; i < 6; ++i) {
        float r = 1.6 * pow(1.75, i);              // 1.6 .. 26 m
        float t = r / flat_;
        if (t > dist || flat_ < 0.12) continue;
        float h = gCamY + d.y * t;
        float cols = floor(r * (gSnow > 0 ? 34 : 80));   // columns around the cylinder
        float u = ang * cols + h * gSide * 1.4;
        float col = floor(u);
        float rnd = hash(float2(col, i * 7.0));
        float len = gSnow > 0 ? 1.1 : 2.0;
        float v = (h + gFall * (0.85 + 0.3 * rnd)) / len + rnd * 17.0;
        float cell = floor(v);
        float on = step(1 - gAmount * (gSnow > 0 ? 0.55 : 0.5), hash(float2(col + cell * 3.7, i + cell)));
        float2 f = float2(frac(u) - 0.5, frac(v) - 0.5);
        f.x += (hash(float2(cell, col)) - 0.5) * 0.5;
        float px = max(fwidth(ang * cols), 1e-4);
        float s;
        if (gSnow > 0) {
          float2 q = float2(f.x * 6.2831853 * r / cols, f.y * len);
          float size = 0.011 + 0.010 * hash(float2(cell + 9, col));
          float soft = 0.003 + px * 0.18;
          s = 1 - smoothstep(size, size + soft, length(q));
          s *= 0.85;
        } else {
          float w = max(0.035, px * 0.7);           // (never thinner than a pixel, then fainter)
          s = saturate(1 - abs(f.x) / w) * saturate(0.035 / w + 0.25);
          float L = 0.05 + 0.035 * rnd;             // 25-40 cm streak
          s *= smoothstep(L, L * 0.2, abs(f.y));
          s *= 0.42;
        }
        s *= on * smoothstep(0.12, 0.3, flat_);
        a = 1 - (1 - a) * (1 - saturate(s));
      }
      clip(a - 0.004);
      float3 c = pin.GetFogColor() * (gSnow > 0 ? 1.5 : 1.15);
      return float4(c, a);
    }
  ]]
}

render.on('main.track.transparent', function()
  if open < 0.02 then return end
  local sim = ac.getSim()
  pass.values.gFall = fall
  pass.values.gSide = sideways
  pass.values.gCamY = sim.cameraPosition.y % 512
  pass.values.gAmount = math.max(rain, snow) * open
  render.fullscreenPass(pass)
end)

local chk, want = 0, 1
function script.update(dt)
  local sim = ac.getSim()
  if sim.isPaused then return end
  fall = (fall + dt * (snow > 0 and 1.3 or 8.5)) % 4096
  local w = ac.getWindVelocity and ac.getWindVelocity() or vec3()
  sideways = math.max(-0.6, math.min(0.6, (w.x + w.z) * (snow > 0 and 0.08 or 0.02)))
  chk = chk + dt
  if chk > 0.2 then
    chk = 0
    local free = 0
    for _, o in ipairs({ vec3(0, 1, 0), vec3(4, 1, 0), vec3(-4, 1, 0), vec3(0, 1, 4), vec3(0, 1, -4) }) do
      local h = physics.raycastTrack(sim.cameraPosition + o, UP, 40)
      if h < 0 then free = free + 1 end
    end
    want = free / 5
  end
  open = open + (want - open) * math.min(1, dt * 3)
end
