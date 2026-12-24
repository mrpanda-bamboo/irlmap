"""Drive test without a human: starts AC in keyboard mode, presses real keys (W, T, F ...)
and records what the car and camera did.

    py tools/drivetest.py <track> [car]

A small probe app (apps/lua/irlmap_probe, removed afterwards) logs speed, gear, gas and the
camera distance every 0.25 s; desktop screenshots show the HUD and the free camera. The user's
race.ini, controls.ini and assists.ini are restored at the end.
"""

import ctypes
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from irlmap import ac  # noqa: E402

ac.QUIET = "--focus" not in sys.argv     # tests run minimised + muted; --focus: a normal window (needs the keyboard)
if not ac.QUIET:
    sys.argv.remove("--focus")

OUT = Path(__file__).resolve().parents[1] / "cache" / "shots" / "drivetest"
SPEEDO = "dial"   # irlmap Speedometer style for the run (--digital)

PROBE = r"""
local out = '%OUT%'
local car = ac.getCar(0)
local acc, t, lines, started, listed = 0, 0, {}, false, false
function script.update(dt)
  dt = dt or 0
  acc, t = acc + dt, t + dt
  if not started and t > 3 then
    started = true
    local w = {}
    for _, x in ipairs(ac.getAppWindows()) do w[#w + 1] = x.name .. ' | ' .. x.title .. ' | ' .. tostring(x.visible) end
    io.save(out .. '/windows.txt', table.concat(w, '\n'))
    ac.tryToStart(true)
  end
  if not listed and t > 9 then
    listed = true
    local w = {}
    for _, x in ipairs(ac.getAppWindows()) do w[#w + 1] = x.name .. ' | ' .. tostring(x.visible) end
    io.save(out .. '/windows_later.txt', table.concat(w, '\n'))
  end
  if acc < 0.25 then return end
  acc = 0
  local sim = ac.getSim()
  lines[#lines + 1] = string.format('%.2f;%.1f;%d;%.0f;%.2f;%.2f;%.1f;%.1f;%.1f;%.1f;%s;%s;%s;%s', t, car.speedKmh,
    car.gear, car.rpm, car.gas, car.brake, car.position.x, car.position.y, car.position.z,
    sim.cameraPosition:distance(car.position), tostring(sim.isPaused), tostring(sim.isWindowForeground),
    tostring(sim.isInMainMenu), tostring(sim.isSessionStarted)) .. string.format(';%.2f', car.velocity:dot(car.look))
  io.save(out .. '/probe.txt', table.concat(lines, '\n'))
  if io.fileExists(out .. '/quit.txt') then ac.shutdownAssettoCorsa() end
end
"""

VK = {"W": 0x57, "A": 0x41, "S": 0x53, "D": 0x44, "T": 0x54, "Y": 0x59, "F": 0x46, "CTRL": 0x11, "LCTRL": 0xA2}
user32 = ctypes.windll.user32


def key(name, down):
    if ac.QUIET:    # keybd_event goes to whatever window is in front: that is someone's work, not AC
        raise SystemExit("this test presses real keys: run it with --focus while nobody uses the PC")
    vk = VK[name]
    scan = user32.MapVirtualKeyW(vk, 0)
    user32.keybd_event(vk, scan, 0 if down else 2, 0)


def tap(*names, hold=0.15):
    for n in names:
        key(n, True)
    time.sleep(hold)
    for n in reversed(names):
        key(n, False)


def focus_ac():
    """Bring AC to the front. Windows refuses SetForegroundWindow from a background process unless
    it has just received input, so tap Alt first; a click into the middle of the 3D view seals it."""
    if ac.QUIET:
        return None
    hwnd = user32.FindWindowW(None, "Assetto Corsa")
    if hwnd:
        user32.keybd_event(0x12, 0, 0, 0)
        user32.keybd_event(0x12, 0, 2, 0)
        user32.ShowWindow(hwnd, 9)
        user32.SetForegroundWindow(hwnd)
    w, h = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    user32.SetCursorPos(w // 2, h * 2 // 3)
    user32.mouse_event(2, 0, 0, 0, 0)
    time.sleep(0.05)
    user32.mouse_event(4, 0, 0, 0, 0)
    return hwnd


def screenshot(path):
    if ac.QUIET:    # (AC is minimised: this would photograph the user's desktop)
        return
    # DPI aware: with display scaling the bounds were the scaled ones and only the top left of the
    # screen was captured (the bottom-centre speedometer was missing)
    ps = ("Add-Type -MemberDefinition '[DllImport(\"user32.dll\")] public static extern bool SetProcessDPIAware();' "
          "-Name Dpi -Namespace W; [void][W.Dpi]::SetProcessDPIAware();"
          "Add-Type -AssemblyName System.Windows.Forms,System.Drawing;"
          "$b=[System.Windows.Forms.Screen]::PrimaryScreen.Bounds;"
          "$i=New-Object System.Drawing.Bitmap $b.Width,$b.Height;"
          "$g=[System.Drawing.Graphics]::FromImage($i);$g.CopyFromScreen($b.Location,[System.Drawing.Point]::Empty,$b.Size);"
          f"$i.Save('{path}',[System.Drawing.Imaging.ImageFormat]::Jpeg)")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=False)


def rows():
    f = OUT / "probe.txt"
    if not f.exists():
        return []
    out = []
    for line in f.read_text().splitlines():
        p = line.split(";")
        out.append({"t": float(p[0]), "kmh": float(p[1]), "gear": int(p[2]), "rpm": float(p[3]), "gas": float(p[4]),
                    "brake": float(p[5]), "pos": tuple(map(float, p[6:9])), "cam": float(p[9]),
                    "fg": p[11] == "true", "menu": p[12] == "true", "started": p[13] == "true"})
    return out


def wait_until(cond, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = rows()
        if r and cond(r):
            return r
        time.sleep(0.5)
    return rows()


def main(track, car="ks_toyota_gt86"):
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
    skin = next((c["skins"][0]["id"] for c in ac.cars() if c["id"] == car and c.get("skins")), "")
    log = {}
    proc = None
    try:
        proc = ac.launch(track, car, skin, keyboard=True, vr=False,   # on the monitor (screenshots)
                         hud={"speedo": {"enabled": True, "style": SPEEDO, "scale": 1.0, "opacity": 0.85,
                                         "rpm": True, "shift_light": True, "gear": True, "mph": False}})
        log["assists_ini"] = [ln for ln in (cfg / "assists.ini").read_text().splitlines() if "AUTO_" in ln]
        r = wait_until(lambda r: len(r) > 8, 180)
        log["loaded"] = bool(r)
        if not r:
            raise RuntimeError("probe app did not report (Lua error? see custom_shaders_patch.log)")
        time.sleep(3)
        focus_ac()
        time.sleep(1)
        screenshot(OUT / "0_start.jpg")
        last = rows()[-1]
        log["foreground"], log["in_menu"], log["session_started"] = last["fg"], last["menu"], last["started"]
        # 1. stopwatch: T starts it
        tap("T")
        # 1b. free camera on and off while standing: the car must be released afterwards (2. drives)
        tap("F")
        time.sleep(2)
        log["held_in_freecam"] = rows()[-1]["brake"]
        tap("F")
        time.sleep(1)
        # 2. drive: hold W for 12 s
        t_go = rows()[-1]["t"]
        key("W", True)
        time.sleep(12)
        screenshot(OUT / "1_driving.jpg")
        key("W", False)
        r = rows()
        drive = [x for x in r if x["t"] >= t_go]
        log["max_kmh"] = max((x["kmh"] for x in drive), default=0)
        log["gears"] = sorted({x["gear"] for x in drive})
        log["max_gas"] = max((x["gas"] for x in drive), default=0)
        # 3. brake with S
        key("S", True)
        time.sleep(4)
        key("S", False)
        r = rows()
        log["kmh_after_brake"] = r[-1]["kmh"]
        log["max_brake"] = max((x["brake"] for x in r if x["t"] >= t_go), default=0)
        # 4. steering: A then D at low speed (position change sideways is enough as a sign)
        key("W", True)
        key("A", True)
        time.sleep(2.5)
        key("A", False)
        key("D", True)
        time.sleep(2.5)
        key("D", False)
        key("W", False)
        screenshot(OUT / "2_steer.jpg")
        # 5. free camera: F, fly forward/up, camera must leave the car
        tap("F")
        time.sleep(1)
        key("W", True)
        time.sleep(3)
        key("W", False)
        time.sleep(0.5)
        screenshot(OUT / "3_freecam.jpg")
        r = rows()
        log["freecam_distance"] = r[-1]["cam"]
        log["car_kmh_in_freecam"] = r[-1]["kmh"]
        tap("F")
        time.sleep(1.5)
        log["cam_back"] = rows()[-1]["cam"]
        # the car must be released again after the free camera: reverse (gear down at standstill,
        # the user's GEARDN key) and back away from whatever the blind test drove into
        tap("LCTRL")
        time.sleep(0.5)
        key("W", True)
        time.sleep(3)
        key("W", False)
        log["kmh_after_freecam"] = max(x["kmh"] for x in rows()[-12:])
        log["gear_after_freecam"] = rows()[-1]["gear"]
        key("S", True)
        time.sleep(3)
        key("S", False)
        # 6. stopwatch reset
        screenshot(OUT / "4_before_reset.jpg")
        tap("Y")
        time.sleep(1)
        screenshot(OUT / "5_after_reset.jpg")
        (OUT / "quit.txt").write_text("1")
        for _ in range(40):
            if proc.poll() is not None:
                break
            time.sleep(1)
        if proc.poll() is None:   # hung after "CLEAN EXIT": it would keep the track files locked
            proc.kill()
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        for n in VK:
            key(n, False)
        if backup is not None:
            (cfg / "race.ini").write_bytes(backup)
        ac.set_input(False)
        if was_vr:
            ac.set_vr(True)   # the user plays in the headset
        shutil.rmtree(app, ignore_errors=True)
    (OUT / "result.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--digital"]
    if "--digital" in sys.argv:
        SPEEDO = "digital"
    main(*args)
