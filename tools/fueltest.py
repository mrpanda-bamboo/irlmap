"""In-game test of the refuelling bays, minimised and muted, no keys pressed (run it in a terminal tab):

    py tools/fueltest.py <track> [car]

A probe app puts the car, nearly empty, 20 m before a green bay, rolls it in and stops there. The HUD app must fill
the tank in about 15 s; then the car drives off with 6 s of a second filling done: the filling must stop.
Results: cache/shots/fueltest/result.json + pictures (the game's own screenshots)."""

import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irlmap import ac  # noqa: E402

OUT = ROOT / "cache" / "shots" / "fueltest"
PROBE = r"""
local out = '%OUT%'
local car = ac.getCar(0)
local data = JSON.parse(io.load(ac.getTrackDataFilename('irlmap_fuel.json')))
local b = data.bays[1]
local p, d = vec3(b.p[1], b.p[2], b.p[3]), vec3(b.d[1], 0, b.d[2])
local st, stT, t, acc, rows, started, ctl = 'wait', 0, 0, 0, {}, false, nil
local shots = {}
local function stage(n) st, stT = n, 0 end
local function shot(n)
  if shots[n] then return end
  shots[n] = true
  ac.makeScreenshot(out .. '/' .. n .. '.jpg', ac.ScreenshotFormat.JPG, function() end)
end
local function place(back, v)
  physics.setCarPosition(0, p - d * back + vec3(0, 0.3, 0), -d)
  physics.setCarVelocity(0, d * v)
end
local function brake(x)
  ctl = ctl or ac.overrideCarControls(0)
  if ctl then ctl.brake, ctl.gas, ctl.handbrake, ctl.clutch = x, 0, x, 0 end
end
function script.update(dt)
  dt = dt or 0
  t, stT, acc = t + dt, stT + dt, acc + dt
  local sim = ac.getSim()
  if not started and t > 3 then started = true ac.tryToStart(true) end
  if st == 'wait' then
    if sim.isSessionStarted and not sim.isInMainMenu and t > 10 then
      physics.setCarFuel(0, 5) place(9, 0) stage('before')
    end
  elseif st == 'before' then
    brake(1)
    if stT > 2 then shot('1_before') end
    if stT > 4 then physics.setCarFuel(0, 5) place(0, 0) stage('fill') end
  elseif st == 'fill' then
    brake(1)
    if stT > 8 then shot('2_filling') end
    if stT > 19 then shot('3_full') end
    if stT > 22 then physics.setCarFuel(0, 5) place(0, 0) stage('again') end
  elseif st == 'again' then
    brake(1)
    if stT > 7 then place(14, 0) stage('away') end
  elseif st == 'away' then
    brake(1)
    if stT > 5 then stage('done') end
  end
  if acc >= 0.25 then
    acc = 0
    rows[#rows + 1] = string.format('%.2f;%s;%.2f;%.2f;%.1f;%.2f;%.1f', t, st, stT, car.fuel, car.speedKmh, car.position:distance(p), car.maxFuel)
    io.save(out .. '/probe.txt', table.concat(rows, '\n'))
  end
  if st == 'done' and stT > 1 then ac.shutdownAssettoCorsa() end
end
"""


def main(track, car="ks_toyota_gt86"):
    if ac.is_running():
        raise SystemExit("Assetto Corsa is running: not touched")
    ac.QUIET = True
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    app = ac.ac_root() / "apps" / "lua" / "irlmap_probe"
    app.mkdir(parents=True, exist_ok=True)
    (app / "manifest.ini").write_text("[ABOUT]\nNAME = irlmap probe\n\n[CORE]\nLAZY = NONE\n", encoding="utf-8")
    (app / "irlmap_probe.lua").write_text(PROBE.replace("%OUT%", OUT.as_posix()), encoding="utf-8")
    race = ac.cfg_dir() / "race.ini"
    backup = race.read_bytes() if race.exists() else None
    was_vr = ac.vr_mode()
    skin = next((c["skins"][0]["id"] for c in ac.cars() if c["id"] == car and c.get("skins")), "")
    proc = None
    try:
        proc = ac.launch(track, car, skin, keyboard=True, vr=False, hud={"timer": {"auto_open": True, "refuel": True}})
        t0 = time.time()
        while proc.poll() is None and time.time() - t0 < 240:
            time.sleep(1)
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        shutil.rmtree(app, ignore_errors=True)
        if backup is not None:
            race.write_bytes(backup)
        ac.set_input(False)
        if was_vr and was_vr != "off":
            ac.set_vr(was_vr)
    f = OUT / "probe.txt"
    rows = [r.split(";") for r in f.read_text().splitlines()] if f.exists() else []
    fill = [(float(r[2]), float(r[3])) for r in rows if r[1] == "fill"]
    size = float(rows[-1][6]) if rows else 0.0
    full = next((q for q, v in fill if v > size - 0.3), None)
    again, away = ([float(r[3]) for r in rows if r[1] == n] for n in ("again", "away"))
    res = {"tank": size, "start": fill[0][1] if fill else None, "full_after_s": full,
           "second_filling": again[-1] if again else None, "after_leaving": away[-1] if away else None}
    res["ok"] = bool(full and 12 < full < 19 and again and away and 6 < again[-1] < size - 5 and away[-1] <= again[-1] + 1.5)
    log = ac.ac_root() / "apps" / "lua" / "irlmap_hud" / "hud.log"
    res["hud_log"] = [ln for ln in log.read_text(errors="ignore").splitlines() if "refuel" in ln] if log.exists() else []
    (OUT / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
