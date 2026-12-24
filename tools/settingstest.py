"""In-game check of the irlmap Settings app: py tools/settingstest.py [track]

Opens the Settings window, screenshots it, then changes live.json the way the app does (auto reset off,
digital speedometer) and checks that the timer app took it over (hud.log) and the speedometer switched
(screenshot). Results in cache/shots/settingstest/.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import drivetest as D  # noqa: E402
from irlmap import ac  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "cache" / "shots" / "settingstest"

PROBE = r"""
local out = '%OUT%'
local t, started, opened = 0, false, false
function script.update(dt)
  t = t + (dt or 0)
  if not started and t > 3 then started = true ac.tryToStart(true) end
  local sim = ac.getSim()
  if sim.isSessionStarted and not sim.isInMainMenu and t > 8 and not opened then
    local w = ac.accessAppWindow('IMGUI_LUA_irlmap Settings_main')
    if w and w:valid() then
      w:setVisible(true)
      local u = ac.getUI()
      w:move(vec2(math.floor(u.windowSize.x * 0.35), math.floor(u.windowSize.y * 0.15)))
      opened = true
      io.save(out .. '/opened.txt', '1')
    end
  end
  if io.fileExists(out .. '/quit.txt') then ac.shutdownAssettoCorsa() end
end
"""


def main(track="irl_glarus_netstal", car="ks_toyota_gt86"):
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.*"):
        f.unlink()
    app = ac.ac_root() / "apps" / "lua" / "irlmap_probe"
    app.mkdir(parents=True, exist_ok=True)
    (app / "manifest.ini").write_text("[ABOUT]\nNAME = irlmap probe\n\n[CORE]\nLAZY = NONE\n", encoding="utf-8")
    (app / "irlmap_probe.lua").write_text(PROBE.replace("%OUT%", str(OUT).replace("\\", "/")), encoding="utf-8")
    cfg = ac.cfg_dir()
    backup = (cfg / "race.ini").read_bytes() if (cfg / "race.ini").exists() else None
    was_vr = ac.vr_mode()
    live = ac.ac_root() / "apps" / "lua" / "irlmap_options" / "live.json"
    res = {}
    proc = None
    try:
        proc = ac.launch(track, car, "", keyboard=True, vr=False,
                         hud={"timer": {"auto_open": True, "auto_reset": True}, "speedo": {"enabled": True, "style": "dial"}})
        t0 = time.time()
        while time.time() - t0 < 200 and not (OUT / "opened.txt").exists():
            time.sleep(0.5)
        res["opened"] = (OUT / "opened.txt").exists()
        time.sleep(3)
        D.focus_ac()
        time.sleep(1)
        D.screenshot(OUT / "1_settings_window.jpg")
        res["live_at_start"] = json.loads(live.read_text()) if live.exists() else None
        d = res["live_at_start"] or {"hud": {"timer": {}, "speedo": {}}}
        d["hud"]["timer"]["auto_reset"] = False
        d["hud"]["speedo"]["style"] = "digital"
        live.write_text(json.dumps(d))
        time.sleep(3)
        D.screenshot(OUT / "2_after_change.jpg")
        hl = ac.ac_root() / "apps" / "lua" / "irlmap_hud" / "hud.log"
        res["hud_live_lines"] = [ln for ln in hl.read_text(errors="ignore").splitlines() if "live settings" in ln]
        (OUT / "quit.txt").write_text("1")
        for _ in range(40):
            if proc.poll() is not None:
                break
            time.sleep(1)
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        import shutil
        shutil.rmtree(app, ignore_errors=True)   # (left behind, it shut every later AC start down)
        if backup is not None:
            (cfg / "race.ini").write_bytes(backup)
        ac.set_input(False)
        if was_vr and was_vr != "off":
            ac.set_vr(was_vr)
        if live.exists():
            live.unlink()            # a test value must not reach the launcher's settings
        csp = Path.home() / "Documents" / "Assetto Corsa" / "logs" / "custom_shaders_patch.log"
        if csp.exists():
            res["csp_errors"] = [ln for ln in csp.read_text(errors="ignore").splitlines()
                                 if "irlmap_options" in ln or ("irlmap" in ln and "error" in ln.lower())][-10:]
        (OUT / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
