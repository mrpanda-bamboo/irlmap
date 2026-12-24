"""In-game test of the round-18 features without a human (keyboard mode, real key presses):

    py tools/hudtest.py <track> [car]

1. free camera: W / A / E / Space pressed while it flies -> the car must not move, steer or shift;
   afterwards it drives again;
2. run timer: drive through the start line (hud.log "start line crossed");
3. reset car (R): back ~5 s, on the road, slower;
4. refuel: the probe puts the car next to a pump of data/irlmap_fuel.json with 5 l, the HUD must fill
   the tank after 2 + 15 s standing still (fuel consumption is switched on for the test);
5. distance statistics: apps/lua/irlmap_hud/stats.json written.
The user's race.ini, controls.ini, assists.ini and VR mode are restored at the end.
Results: cache/shots/hudtest/result.json, probe.txt, hud.log, screenshots.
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

OUT = Path(__file__).resolve().parents[1] / "cache" / "shots" / "hudtest"
D.OUT = OUT

PROBE = r"""
local out = '%OUT%'
local car = ac.getCar(0)
local acc, t, lines, started = 0, 0, {}, false
local pumps = nil
do
  local f = ac.getTrackDataFilename('irlmap_fuel.json')
  if io.fileExists(f) then pumps = JSON.parse(io.load(f)).pumps end
end
local moved = false
function script.update(dt)
  dt = dt or 0
  acc, t = acc + dt, t + dt
  if not started and t > 3 then started = true ac.tryToStart(true) end
  if not moved and io.fileExists(out .. '/go_pump.txt') and pumps and pumps[1] then
    moved = true
    local p = vec3(pumps[1][1], pumps[1][2], pumps[1][3])
    local ok = physics.allowed()
    if ok then
      physics.setCarPosition(0, p + vec3(0, 0.5, 2.6), vec3(1, 0, 0))
      physics.setCarVelocity(0, vec3(0, 0, 0))
      physics.setCarFuel(0, 5)
    end
    io.save(out .. '/pump.txt', string.format('%s %.1f %.1f %.1f', tostring(ok), p.x, p.y, p.z))
  end
  if acc < 0.25 then return end
  acc = 0
  local sim = ac.getSim()
  lines[#lines + 1] = string.format('%.2f;%.1f;%d;%.0f;%.2f;%.2f;%.1f;%.1f;%.1f;%.1f;%s;%s;%s;%s', t, car.speedKmh,
    car.gear, car.rpm, car.gas, car.brake, car.position.x, car.position.y, car.position.z,
    sim.cameraPosition:distance(car.position), tostring(sim.isPaused), tostring(sim.isWindowForeground),
    tostring(sim.isInMainMenu), tostring(sim.isSessionStarted))
    .. string.format(';%.2f;%.1f;%.2f;%.3f;%s', car.steer, car.fuel, sim.fuelConsumptionRate, car.up.y,
    tostring(physics.allowed()))
  io.save(out .. '/probe.txt', table.concat(lines, '\n'))
  if io.fileExists(out .. '/quit.txt') then ac.shutdownAssettoCorsa() end
end
"""

D.VK.update({"E": 0x45, "SPACE": 0x20, "R": 0x52, "Q": 0x51})


def extra():
    """steer, fuel, fuel rate, up.y, physics allowed of every probe row."""
    f = OUT / "probe.txt"
    out = []
    for line in f.read_text().splitlines() if f.exists() else []:
        p = line.split(";")
        if len(p) >= 19:
            out.append({"t": float(p[0]), "kmh": float(p[1]), "gear": int(p[2]), "gas": float(p[4]),
                        "pos": tuple(map(float, p[6:9])), "steer": float(p[14]), "fuel": float(p[15]),
                        "rate": float(p[16]), "up": float(p[17]), "phys": p[18] == "true"})
    return out


def hud_log():
    f = ac.ac_root() / "apps" / "lua" / "irlmap_hud" / "hud.log"
    return f.read_text(errors="ignore").splitlines() if f.exists() else []


def main(track, car="ks_toyota_gt86"):
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.*"):
        f.unlink()
    app = ac.ac_root() / "apps" / "lua" / "irlmap_probe"
    app.mkdir(parents=True, exist_ok=True)
    (app / "manifest.ini").write_text("[ABOUT]\nNAME = irlmap probe\n\n[CORE]\nLAZY = NONE\n", encoding="utf-8")
    (app / "irlmap_probe.lua").write_text(PROBE.replace("%OUT%", str(OUT).replace("\\", "/")), encoding="utf-8")
    stats = ac.ac_root() / "apps" / "lua" / "irlmap_hud" / "stats.json"
    stats_before = stats.read_bytes() if stats.exists() else None
    cfg = ac.cfg_dir()
    backup = (cfg / "race.ini").read_bytes() if (cfg / "race.ini").exists() else None
    assists = cfg / "assists.ini"
    assists_orig = assists.read_bytes() if assists.exists() else None
    if assists_orig is not None:   # fuel consumption on for the refuel test
        t = assists_orig.decode("utf-8", "ignore")
        assists.write_bytes(t.replace("FUEL_RATE=0", "FUEL_RATE=1").encode("utf-8"))
    was_vr = ac.vr_mode()
    skin = next((c["skins"][0]["id"] for c in ac.cars() if c["id"] == car and c.get("skins")), "")
    log = {}
    proc = None
    try:
        proc = ac.launch(track, car, skin, keyboard=True, vr=False,
                         hud={"timer": {"auto_open": True, "keys": {"watch": 0x54, "watch_reset": 0x59, "reset_car": 0x52}},
                              "freecam": {"key": 0x46}})
        r = D.wait_until(lambda r: len(r) > 8, 180)
        if not r:
            raise RuntimeError("probe app did not report (Lua error? see custom_shaders_patch.log)")
        time.sleep(4)
        D.focus_ac()
        time.sleep(1)
        D.screenshot(OUT / "0_start.jpg")
        e = extra()
        log["physics_allowed"] = e[-1]["phys"] if e else None
        log["fuel_rate"] = e[-1]["rate"] if e else None
        # 1. free camera: every control pressed, the car must stay put
        D.tap("F")
        time.sleep(1)
        t0 = extra()[-1]["t"]
        gear0 = extra()[-1]["gear"]
        D.key("W", True)
        D.key("A", True)
        time.sleep(3)
        D.tap("E")
        D.tap("SPACE")
        D.key("A", False)
        D.key("D", True)
        time.sleep(1.5)
        D.key("D", False)
        D.key("W", False)
        D.screenshot(OUT / "1_freecam.jpg")
        fc = [x for x in extra() if x["t"] >= t0]
        log["freecam_max_kmh"] = max(x["kmh"] for x in fc)
        log["freecam_max_gas"] = max(x["gas"] for x in fc)
        log["freecam_max_abs_steer"] = max(abs(x["steer"]) for x in fc)
        log["freecam_gears"] = sorted({x["gear"] for x in fc})
        log["gear_before_freecam"] = gear0
        D.tap("F")
        time.sleep(1.5)
        # 2. drive off through the start line
        t1 = extra()[-1]["t"]
        D.key("W", True)
        time.sleep(10)
        D.key("W", False)
        dr = [x for x in extra() if x["t"] >= t1]
        log["drive_max_kmh"] = max(x["kmh"] for x in dr)
        log["drive_max_abs_steer"] = max(abs(x["steer"]) for x in dr)
        D.screenshot(OUT / "2_driving.jpg")
        time.sleep(1)
        # 3. reset car
        before = extra()[-1]
        D.tap("R")
        time.sleep(1.5)
        after = extra()[-1]
        log["reset_jump_m"] = round(((before["pos"][0] - after["pos"][0]) ** 2 + (before["pos"][2] - after["pos"][2]) ** 2) ** 0.5, 1)
        log["kmh_before_reset"], log["kmh_after_reset"] = before["kmh"], after["kmh"]
        D.screenshot(OUT / "3_after_reset.jpg")
        D.key("S", True)
        time.sleep(3)
        D.key("S", False)
        # 4. refuel
        (OUT / "go_pump.txt").write_text("1")
        time.sleep(2)
        log["pump"] = (OUT / "pump.txt").read_text() if (OUT / "pump.txt").exists() else None
        log["fuel_at_pump"] = extra()[-1]["fuel"]
        time.sleep(8)
        D.screenshot(OUT / "4_refuelling.jpg")
        time.sleep(14)
        log["fuel_after_wait"] = extra()[-1]["fuel"]
        D.screenshot(OUT / "5_refuelled.jpg")
        # 5. stats: at least 30 s of driving time have passed
        time.sleep(3)
        (OUT / "quit.txt").write_text("1")
        for _ in range(40):
            if proc.poll() is not None:
                break
            time.sleep(1)
        if proc.poll() is None:
            proc.kill()
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        for n in D.VK:
            D.key(n, False)
        if backup is not None:
            (cfg / "race.ini").write_bytes(backup)
        ac.set_input(False)
        if assists_orig is not None:
            assists.write_bytes(assists_orig)
        if was_vr and was_vr != "off":
            ac.set_vr(was_vr)
        shutil.rmtree(app, ignore_errors=True)
    hl = hud_log()
    log["hud_log"] = hl[-40:]
    log["stats_json"] = stats.read_text() if stats.exists() else None
    if stats_before is not None:     # the test drive is no real driving: put the user's numbers back
        stats.write_bytes(stats_before)
    elif stats.exists():
        stats.unlink()
    (OUT / "result.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
