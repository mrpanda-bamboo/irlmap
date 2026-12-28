"use strict";
/* Settings, Logs and About: launcher preferences (settings.json) and Assetto Corsa's own settings
   (its cfg folder), written as soon as a control changes. Uses the helpers of app.js. */

const ACCENTS = { blue: ["#0071e3", "#0a84ff"], purple: ["#8944ab", "#bf5af2"], pink: ["#e30f59", "#ff375f"],
  red: ["#e0352b", "#ff453a"], orange: ["#f56300", "#ff9f0a"], green: ["#1d9a46", "#30d158"], graphite: ["#6e6e73", "#98989d"] };
const prefs = { data: null, about: null, game: null };

const OS_THEME = { dark: null };
async function pollOsTheme() {
  try {
    const r = await fetch("/api/ostheme", { cache: "no-store" }).then((x) => x.json());
    if (r.dark !== OS_THEME.dark) {
      OS_THEME.dark = r.dark;
      const s = (typeof prefs !== "undefined" && prefs.data) || JSON.parse(localStorage.getItem("irlmap.look") || "null");
      if (s) applyAppearance(s);
    }
  } catch { /* offline */ }
  setTimeout(pollOsTheme, 4000);
}
pollOsTheme();

function applyAppearance(s) {
  const root = document.documentElement;
  // "System" follows Windows itself (GET /api/ostheme, polled), the page's prefers-color-scheme is only the fallback
  const sysDark = OS_THEME.dark ?? matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = s.theme === "light" || s.theme === "dark" ? s.theme : (sysDark ? "dark" : "light");
  const look = ["telemetry", "glass"].includes(s.look) ? s.look : "classic";
  if (root.dataset.look !== look) { root.dataset.look = look; document.dispatchEvent(new CustomEvent("irlmap:look", { detail: look })); }
  const dark = root.dataset.theme === "dark";
  const a = ACCENTS[s.accent] || ACCENTS.blue;
  root.style.setProperty("--accent", a[dark ? 1 : 0]);
  try { localStorage.setItem("irlmap.look", JSON.stringify({ theme: s.theme, accent: s.accent, look: s.look })); } catch { /* private mode */ }
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => prefs.data && applyAppearance(prefs.data));
try { const look = JSON.parse(localStorage.getItem("irlmap.look") || "null"); if (look) applyAppearance(look); } catch { /* none yet */ }

/* ---------- controls ---------- */
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

function row(label, control, help) {
  const r = el("div", "set-row");
  const l = el("div", "set-label");
  l.append(el("div", null, label));
  if (help) l.append(el("div", "set-help", help));
  r.append(l, control);
  return r;
}

function switchCtl(value, onChange) {
  const lab = el("label", "switch");
  const inp = el("input"); inp.type = "checkbox"; inp.checked = !!value;
  inp.onchange = () => onChange(inp.checked);
  lab.append(inp, el("span", "track"));
  return lab;
}

function selectCtl(options, value, onChange) {
  const sel = el("select", "select");
  for (const o of options) {
    const opt = el("option", null, o.label); opt.value = o.value;
    if (String(o.value) === String(value)) opt.selected = true;
    sel.append(opt);
  }
  sel.onchange = () => onChange(sel.value);
  return sel;
}

function segCtl(options, value, onChange) {
  const seg = el("div", "segmented small");
  for (const o of options) {
    const b = el("button", String(o.value) === String(value) ? "on" : "", o.label);
    b.onclick = () => { seg.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b)); onChange(o.value); };
    seg.append(b);
  }
  return seg;
}

function rangeCtl(min, max, step, value, fmt, onChange) {
  const wrap = el("div", "set-range");
  const inp = el("input"); inp.type = "range"; inp.min = min; inp.max = max; inp.step = step; inp.value = value;
  const out = el("span", "num", fmt(+value));
  const send = debounce(onChange, 250);
  inp.oninput = () => { out.textContent = fmt(+inp.value); send(+inp.value); };
  wrap.append(inp, out);
  return wrap;
}

function textCtl(value, max, onChange, width) {
  const inp = el("input", "set-text"); inp.type = "text"; inp.value = value || ""; inp.maxLength = max;
  if (width) inp.style.width = width;
  inp.onchange = () => onChange(inp.value.trim());
  return inp;
}

/* Windows virtual-key codes (what Assetto Corsa and its Lua apps use) and their names */
const VK_NAMES = { 8: "Backspace", 9: "Tab", 13: "Enter", 16: "Shift", 17: "Ctrl", 18: "Alt", 20: "Caps Lock", 27: "Esc",
  32: "Space", 33: "Page Up", 34: "Page Down", 35: "End", 36: "Home", 37: "←", 38: "↑", 39: "→", 40: "↓", 45: "Insert", 46: "Delete",
  96: "Num 0", 97: "Num 1", 98: "Num 2", 99: "Num 3", 100: "Num 4", 101: "Num 5", 102: "Num 6", 103: "Num 7", 104: "Num 8", 105: "Num 9",
  186: "Ü", 187: "+", 188: ",", 189: "-", 190: ".", 191: "§", 192: "Ö", 219: "'", 220: "^", 221: "¨", 222: "Ä", 226: "<" };
const vkName = (c) => VK_NAMES[c] || (c >= 112 && c <= 123 ? `F${c - 111}` : (c >= 48 && c <= 90 ? String.fromCharCode(c) : `Key ${c}`));

/* a button that shows a key and, when clicked, waits for the next key press */
function keyCtl(code, onChange) {
  const b = el("button", "keycap", vkName(code));
  b.onclick = () => {
    b.classList.add("listening"); b.textContent = "Press a key …";
    const done = (e) => {
      e.preventDefault(); e.stopPropagation();
      window.removeEventListener("keydown", done, true);
      b.classList.remove("listening");
      if (e.keyCode === 27) { b.textContent = vkName(code); return; }   // Esc: keep the old key
      code = e.keyCode; b.textContent = vkName(code); onChange(code);
    };
    window.addEventListener("keydown", done, true);
  };
  return b;
}

function saved(msg = "Saved") {
  const s = $("setSaved") || document.body.appendChild(Object.assign(el("div", "saved-pill"), { id: "setSaved" }));
  s.textContent = msg; s.classList.add("show");
  clearTimeout(saved._t); saved._t = setTimeout(() => s.classList.remove("show"), 1300);
}

async function setPref(key, value) {
  try {
    prefs.data = await post("/api/settings", { [key]: value });
    if (key === "ac_path") $("driveHint").textContent = prefs.data.ac_found ? "" : $("driveHint").textContent;
    applyAppearance(prefs.data);
    saved();
  } catch (e) { toast(e.message); }
}

async function setHud(app, key, value) {
  const hud = JSON.parse(JSON.stringify(prefs.data.hud));
  hud[app][key] = value;
  await setPref("hud", hud);
}

async function setGame(id, value) {
  try {
    const r = await post("/api/game-settings", { [id]: value });
    prefs.game.values = r.values;
    saved();
  } catch (e) { toast(e.message); }
}

/* ---------- groups ---------- */
const GAME_GROUPS = [
  ["audio", "Sound", "Volumes of Assetto Corsa (audio.ini)."],
  ["graphics", "Graphics", "Frame rate and image quality (video.ini). On the monitor only: VR uses the headset's refresh rate."],
  ["camera", "Camera", "Cockpit view."],
  ["assists", "Driving assists", "Used with a wheel or a gamepad. With the keyboard, automatic gears and clutch are always on."],
  ["wheel", "Wheel & force feedback", "Strength and effects only. Button and axis assignments are never touched."],
  ["vr", "VR headset", "Options of the Meta / Oculus runtime (oculus.ini). SteamVR headsets use the SteamVR settings."],
  ["gameplay", "Display in game", "Assetto Corsa's own on-screen displays (gameplay.ini)."],
];

function gameControl(s, v) {
  if (s.kind === "switch") return switchCtl(v, (x) => setGame(s.id, x));
  if (s.kind === "select") return selectCtl(s.options, v, (x) => setGame(s.id, x));
  if (s.kind === "pct") return rangeCtl(0, 1, 0.01, v ?? 0, (x) => `${Math.round(x * 100)} %`, (x) => setGame(s.id, x));
  const dec = s.step < 0.1 ? 2 : (s.step < 1 ? 1 : 0);
  return rangeCtl(s.min, s.max, s.step, v ?? s.min, (x) => `${x.toFixed(dec)}${s.unit === "%" ? " %" : s.unit}`, (x) => setGame(s.id, x));
}

function group(id, title, help) {
  const g = el("section", "set-group"); g.id = `set-${id}`;
  g.append(el("h2", null, title));
  if (help) g.append(el("p", "set-group-help", help));
  const box = el("div", "set-box");
  g.append(box);
  return [g, box];
}

// the section list marks the group that is at the top of the page while scrolling
function spySettings() {
  const view = $("view-settings"), nav = $("setNav");
  if (!view || !nav) return;
  const mark = () => {
    const top = view.getBoundingClientRect().top + 90;
    let cur = null;
    for (const g of document.querySelectorAll("#setGroups .set-group")) if (g.getBoundingClientRect().top <= top) cur = g.id;
    cur = cur || document.querySelector("#setGroups .set-group")?.id;
    for (const b of nav.children) b.classList.toggle("on", "set-" + b.dataset.group === cur || b.dataset.group === cur);
  };
  if (!view.dataset.spy) { view.dataset.spy = "1"; view.addEventListener("scroll", mark, { passive: true }); }
  mark();
}

function renderSettings() {
  requestAnimationFrame(spySettings);
  const s = prefs.data, game = prefs.game, about = prefs.about;
  const host = $("setGroups"); host.innerHTML = "";
  const nav = $("setNav"); nav.innerHTML = "";
  const add = (id, title, help) => {
    const [g, box] = group(id, title, help);
    host.append(g);
    const link = el("button", "set-link", title);
    link.dataset.group = id;
    link.onclick = () => g.scrollIntoView({ behavior: "smooth", block: "start" });
    nav.append(link);
    return box;
  };

  let b = add("general", "General");
  b.append(row("Driver name", textCtl(s.driver, 40, (x) => setPref("driver", x)), "Shown in Assetto Corsa."));
  b.append(row("Nationality", textCtl(s.nation, 3, (x) => setPref("nation", x), "70px"), "Three-letter code, e.g. SUI."));
  b.append(row("Look", segCtl([{ value: "classic", label: "Classic" }, { value: "telemetry", label: "Telemetry" }, { value: "glass", label: "Liquid Glass" }], s.look || "classic", (x) => setPref("look", x)),
    "Telemetry and Liquid Glass show the track on satellite images over 3D terrain."));
  b.append(row("Appearance", segCtl([{ value: "system", label: "System" }, { value: "light", label: "Light" }, { value: "dark", label: "Dark" }], s.theme, (x) => setPref("theme", x))));
  const sw = el("div", "swatches");
  for (const [name, [light, dark]] of Object.entries(ACCENTS)) {
    const d = el("button", "swatch" + (s.accent === name ? " on" : "")); d.title = name[0].toUpperCase() + name.slice(1);
    d.style.background = `linear-gradient(135deg, ${light}, ${dark})`;
    d.onclick = () => { sw.querySelectorAll(".swatch").forEach((x) => x.classList.toggle("on", x === d)); setPref("accent", name); };
    sw.append(d);
  }
  b.append(row("Accent colour", sw));
  b.append(row("Open at start", segCtl([{ value: "library", label: "Library" }, { value: "create", label: "New Track" }], s.start_view, (x) => setPref("start_view", x))));
  b.append(row("Ask before deleting a track", switchCtl(s.confirm_delete, (x) => setPref("confirm_delete", x))));

  b = add("drive", "Controls & VR", "How you drive. Car, time of day and weather are on the track page.");
  b.append(row("Play on", selectCtl([
    { value: "off", label: "Screen" },
    { value: "oculus", label: "VR: Meta / Oculus (Quest via Link or Air Link, Rift)" },
    { value: "openvr", label: "VR: SteamVR (Index, Vive, Pico, Quest via Steam Link, WMR …)" },
  ], s.vr || "off", (x) => setPref("vr", x)), "For VR, start the headset's PC app first (Meta Quest app or SteamVR)."));
  b.append(row("Controls", segCtl([{ value: "wheel", label: "Wheel" }, { value: "keyboard", label: "Keyboard" }, { value: "gamepad", label: "Gamepad" }],
    s.input, async (x) => { await setPref("input", x); renderSettings(); }),
    s.input === "wheel" ? "Your own wheel setup from Assetto Corsa or Content Manager, untouched."
      : s.input === "gamepad" ? "Xbox-compatible controller. Your wheel setup comes back when you switch to Wheel."
        : "Automatic gears and clutch. Your wheel setup comes back when you switch to Wheel."));
  if (s.input === "keyboard") {
    const KEY_LABELS = [["GAS", "Throttle"], ["BRAKE", "Brake"], ["LEFT", "Steer left"], ["RIGHT", "Steer right"],
      ["GEARUP", "Gear up"], ["GEARDN", "Gear down"], ["HANDBRAKE", "Handbrake"]];
    for (const [k, label] of KEY_LABELS)
      b.append(row(label, keyCtl(s.keys[k], (code) => setPref("keys", { ...prefs.data.keys, [k]: code }))));
  }
  const APP_LABELS = [["freecam", "Free camera", "Fly around; the car is held and ignores all inputs."],
    ["reset_car", "Reset car", "Back onto the road a few seconds before a crash."],
    ["watch", "Stopwatch start / stop"], ["watch_reset", "Stopwatch reset"]];
  for (const [k, label, help] of APP_LABELS)
    b.append(row(label, keyCtl(s.app_keys[k], (code) => setPref("app_keys", { ...prefs.data.app_keys, [k]: code })), help));
  b.append(row("Cinematic look", switchCtl(s.cinematic !== false, (x) => setPref("cinematic", x)), "irlmap's colour grading. Off: your own Custom Shaders Patch filter."));

  b = add("session", "Session", "How every drive starts.");
  b.append(row("Time progression", selectCtl([1, 2, 4, 8, 16, 32].map((x) => ({ value: x, label: x === 1 ? "Real time" : `${x}× faster` })), s.time_mult, (x) => setPref("time_mult", +x))));
  b.append(row("Air temperature", rangeCtl(0, 40, 1, s.ambient, (x) => `${x} °C`, (x) => setPref("ambient", x)), "Road temperature follows (+6 °C)."));
  b.append(row("Track grip", selectCtl([{ value: 90, label: "Green (90 %)" }, { value: 95, label: "Slow (95 %)" }, { value: 98, label: "Fast (98 %)" }, { value: 100, label: "Optimum (100 %)" }], s.grip, (x) => setPref("grip", +x))));
  b.append(row("Penalties", switchCtl(s.penalties, (x) => setPref("penalties", x)), "Off is best for open roads."));
  b.append(row("Traffic", segCtl([{ value: "off", label: "Off" }, { value: "light", label: "Light" }, { value: "normal", label: "Normal" }, { value: "heavy", label: "Heavy" }],
    s.traffic || "off", (x) => setPref("traffic", x)),
    "6, 12 or 18 cars on road tracks (built with irlmap 2.7 or later) and in cities (2.14 or later). They keep to the speed limit and stop at red lights."));

  b = add("hud", "In-game HUD", "irlmap's own apps in Assetto Corsa. They are drawn inside the game, so they work on the monitor and in VR.");
  const sp = s.hud.speedo;
  b.append(row("Speedometer", switchCtl(sp.enabled, (x) => setHud("speedo", "enabled", x)), "Speed, gear, RPM and a shift light."));
  b.append(row("Style", segCtl([{ value: "dial", label: "Dial" }, { value: "digital", label: "Digital" }], sp.style, (x) => setHud("speedo", "style", x))));
  b.append(row("Size", rangeCtl(0.6, 2, 0.05, sp.scale, (x) => `${Math.round(x * 100)} %`, (x) => setHud("speedo", "scale", x))));
  b.append(row("Opacity", rangeCtl(0.3, 1, 0.05, sp.opacity, (x) => `${Math.round(x * 100)} %`, (x) => setHud("speedo", "opacity", x))));
  b.append(row("RPM", switchCtl(sp.rpm, (x) => setHud("speedo", "rpm", x))));
  b.append(row("Shift light", switchCtl(sp.shift_light, (x) => setHud("speedo", "shift_light", x)), "Flashes just before the limiter."));
  b.append(row("Gear", switchCtl(sp.gear, (x) => setHud("speedo", "gear", x))));
  b.append(row("Fuel level", switchCtl(sp.fuel, (x) => setHud("speedo", "fuel", x))));
  b.append(row("Automatic car reset", switchCtl(s.hud.timer.auto_reset !== false, (x) => setHud("timer", "auto_reset", x)),
    "Off the road or crashed: the car is put back on the road by itself, pointing the right way and already rolling. R still works when this is off."));
  b.append(row("Timer opens by itself", switchCtl(s.hud.timer.auto_open, (x) => setHud("timer", "auto_open", x)), "Start-to-finish timer on road tracks (T start/stop, Y reset)."));
  b.append(row("Units", el("span", "set-value", game?.values?.mph ? "mph (from Display in game)" : "km/h (from Display in game)")));

  if (game) {
    for (const [gid, title, help] of GAME_GROUPS) {
      const items = game.schema.filter((x) => x.group === gid && game.values[x.id] !== undefined);
      if (!items.length) continue;
      b = add(gid, title, help);
      for (const it of items) b.append(row(it.label, gameControl(it, game.values[it.id])));
    }
  }

  b = add("ac", "Assetto Corsa");
  const found = el("span", "set-value path", s.ac_found || "Not found");
  const pick = el("button", "btn plain small", "Choose …");
  pick.onclick = async () => {
    let path = "";
    if (window.pywebview?.api?.pick_ac) path = await window.pywebview.api.pick_ac();
    else path = prompt("Path of acs.exe or the Assetto Corsa folder") || "";
    if (path) await setPref("ac_path", path), renderSettings();
  };
  const awrap = el("div", "set-inline"); awrap.append(found, pick);
  if (s.ac_path) {
    const auto = el("button", "btn plain small", "Find by itself");
    auto.onclick = async () => { await setPref("ac_path", ""); renderSettings(); };
    awrap.append(auto);
  }
  b.append(row("Folder", awrap, s.ac_path ? "Chosen by hand." : "Found through Steam. Choose it yourself if it is somewhere else."));

  b = add("builds", "Builds", "Defaults for new tracks. Quality is always the highest available.");
  b.append(row("Road corridor", selectCtl([150, 200, 250, 300, 400, 500].map((x) => ({ value: x, label: `${x} m each side` })), s.corridor, (x) => { setPref("corridor", +x); setCorridor(+x); })));
  b.append(row("Build speed", segCtl([{ value: "gentle", label: "Gentle" }, { value: "full", label: "Full" }], s.build_speed || "gentle",
    (x) => setPref("build_speed", x)), "Gentle uses half the processor cores: slower builds, less heat and load. Full uses all but two."));
  b.append(row("Area size", segCtl([1024, 2048, 3072, 4096].map((x) => ({ value: x, label: `${x / 1024} km` })), s.area_size, (x) => { setPref("area_size", x); setSize(x); })));

  const st = prefs.stats;
  if (st) {
    b = add("stats", "Statistics");
    const hrs = st.seconds / 3600;
    const tiles = el("div", "stat-tiles");
    const tile = (v, l) => { const t = el("div", "stat-tile"); t.append(el("div", "num", v), el("small", null, l)); return t; };
    tiles.append(tile(String(st.drives), st.drives === 1 ? "drive" : "drives"),
      tile(hrs >= 1 ? `${hrs.toFixed(1)} h` : `${Math.round(st.seconds / 60)} min`, "in the car"),
      tile(st.metres ? `${(st.metres / 1000).toFixed(0)} km` : "–", "driven"),
      tile(String(about?.tracks ?? "–"), "tracks built"));
    const tr = el("div", "set-row column"); tr.append(tiles); b.append(tr);
    if (st.tracks.length) {
      const list = el("div", "stat-list");
      for (const t of st.tracks) {
        const r = el("div", "stat-line");
        r.append(el("span", null, t.title), el("span", "num", `${t.drives}× · ${Math.round(t.s / 60)} min${t.m ? ` · ${(t.m / 1000).toFixed(0)} km` : ""}`));
        list.append(r);
      }
      b.append(row("Most driven", list));
    }
  }

  b = add("reset", "Storage & reset");
  const cache = el("span", "set-value num", about?.cache_bytes == null ? "Measuring…" : `${(about.cache_bytes / 1e9).toFixed(1)} GB`);
  const clear = el("button", "btn plain small", "Clear");
  clear.onclick = async () => {
    if (!confirm("Delete the downloaded map data (elevation, aerial photos, OpenStreetMap)? Tracks stay. The next build downloads what it needs again.")) return;
    const r = await post("/api/cache/clear");
    cache.textContent = "0.0 GB"; toast(`${(r.freed / 1e9).toFixed(1)} GB freed`);
  };
  const cwrap = el("div", "set-inline"); cwrap.append(cache, clear);
  b.append(row("Downloaded map data", cwrap, "Kept so a rebuild does not download everything again."));
  const restore = el("button", "btn plain small", "Restore");
  restore.onclick = async () => {
    if (!confirm("Put back the Assetto Corsa settings irlmap changed (session, controls, filter, VR mode)?")) return;
    const r = await post("/api/restore-ac");
    toast(r.restored.length ? `Restored: ${r.restored.join(", ")}` : "Nothing to restore");
  };
  b.append(row("Assetto Corsa settings", restore, "Before using Content Manager or the original launcher."));
  const reset = el("button", "btn plain small", "Reset");
  reset.onclick = async () => {
    if (!confirm("Reset the launcher preferences to their defaults? Car, driver and Assetto Corsa's settings are kept.")) return;
    prefs.data = await post("/api/settings/reset"); applyAppearance(prefs.data); renderSettings(); toast("Launcher preferences reset");
  };
  b.append(row("Launcher preferences", reset));
  if (st && st.drives) {
    const rs = el("button", "btn plain small", "Reset");
    rs.onclick = async () => {
      if (!confirm("Delete the driving statistics?")) return;
      await post("/api/stats/reset"); prefs.stats = await api("/api/stats"); renderSettings();
    };
    b.append(row("Statistics", rs));
  }

  if (about) {
    b = add("about", "About");
    const v = about.versions || {};
    b.append(row(`irlmap ${about.version}`, el("span", "set-value num", [v.csp && `CSP ${v.csp}`, v.content_manager && `CM ${v.content_manager}`, about.native ? "fast build engine" : "Python build engine"].filter(Boolean).join(" · "))));
    const latest = about.changelog[0];
    if (latest) {
      const d = el("details", "whatsnew");
      d.append(el("summary", null, `What's new in ${latest.version}: ${latest.title}`));
      const ul = el("ul"); for (const it of latest.items) ul.append(el("li", null, it));
      d.append(ul);
      if (about.changelog.length > 1) {
        const older = el("details", "whatsnew older");
        older.append(el("summary", null, "Earlier versions"));
        for (const c of about.changelog.slice(1)) {
          older.append(el("div", "cl-head", `${c.version}  ${c.title} · ${c.date}`));
          const u = el("ul"); for (const it of c.items) u.append(el("li", null, it));
          older.append(u);
        }
        d.append(older);
      }
      const lr = el("div", "set-row column"); lr.append(d); b.append(lr);
    }
  }

  b = add("logs", "Logs");
  const lb = el("button", "btn plain small", "Open logs");
  lb.onclick = () => show("logs");
  const lw = el("div", "set-inline"); lw.append(lb, folderBtn("logs", "Show folder"));
  b.append(row("Launcher and build logs", lw, "For finding out why a build or a start failed."));
  $("runningBanner").hidden = !(game && game.running);
}

function folderBtn(which, label = "Show") {
  const btn = el("button", "btn plain small", label);
  btn.onclick = () => post("/api/open-folder", { which }).catch((e) => toast(e.message));
  return btn;
}

async function loadSettings() {
  const [s, game, about, st] = await Promise.all([api("/api/settings"), api("/api/game-settings").catch(() => null),
    api("/api/about").catch(() => null), api("/api/stats").catch(() => null)]);
  prefs.data = s; prefs.game = game; prefs.about = about; prefs.stats = st;
  const y = $("view-settings").scrollTop;
  renderSettings();
  $("view-settings").scrollTop = y;
  if (about && about.cache_bytes == null) setTimeout(async () => {   // measured in the background
    prefs.about = await api("/api/about");
    if ($("view-settings").classList.contains("active") && prefs.about.cache_bytes != null) { const y2 = $("view-settings").scrollTop; renderSettings(); $("view-settings").scrollTop = y2; }
  }, 2500);
}

/* ---------- logs ---------- */
const logs = { source: "launcher", level: "all", q: "", timer: null, sources: [] };

async function loadLogs() {
  logs.sources = await api("/api/logs");
  const live = $("logLive"), builds = $("logBuilds");
  live.innerHTML = ""; builds.innerHTML = "";
  for (const s of logs.sources) {
    const li = el("li"); li.dataset.id = s.id;
    li.append(el("div", "name", s.name));
    if (s.build) li.append(el("div", "sub", s.when));
    else li.append(el("div", "sub", s.exists ? new Date(s.mtime * 1000).toLocaleString() : "Not written yet"));
    li.onclick = () => { logs.source = s.id; markLog(); readLog(true); };
    (s.build ? builds : live).append(li);
  }
  if (!builds.children.length) builds.append(el("li", "none", "No builds yet"));
  markLog();
  readLog(true);
}

function markLog() {
  document.querySelectorAll(".log-list li").forEach((li) => li.classList.toggle("active", li.dataset.id === logs.source));
  const s = logs.sources.find((x) => x.id === logs.source);
  $("logName").textContent = s ? s.name : logs.source;
  $("logPath").textContent = s ? s.path : "";
}

async function readLog(jump) {
  clearTimeout(logs.timer);
  if (!$("view-logs").classList.contains("active")) return;
  try {
    const q = new URLSearchParams({ source: logs.source, level: logs.level, q: logs.q, lines: 1500 });
    const r = await api(`/api/logs/read?${q}`);
    const v = $("logView");
    const atEnd = v.scrollTop + v.clientHeight >= v.scrollHeight - 30;
    v.innerHTML = "";
    if (!r.lines.length) v.append(el("div", "log-empty", r.total ? "No lines match the filter." : "This log is empty."));
    const frag = document.createDocumentFragment();
    for (const l of r.lines) {
      const d = el("div", `ll ${l.lv}`);
      d.append(el("span", "ln", String(l.n)), document.createTextNode(l.t));
      frag.append(d);
    }
    v.append(frag);
    if (jump || ($("logFollow").checked && atEnd)) v.scrollTop = v.scrollHeight;
  } catch (e) { $("logView").textContent = e.message; }
  logs.timer = setTimeout(() => readLog(false), 2000);
}

document.querySelectorAll("#logLevel button").forEach((b) => (b.onclick = () => {
  logs.level = b.dataset.level;
  document.querySelectorAll("#logLevel button").forEach((x) => x.classList.toggle("on", x === b));
  readLog(true);
}));
$("logSearch").oninput = debounce(() => { logs.q = $("logSearch").value; readLog(true); }, 250);
$("logCopy").onclick = async () => {
  const text = [...document.querySelectorAll("#logView .ll")].map((d) => d.lastChild.textContent).join("\n");
  try { await navigator.clipboard.writeText(text); toast("Copied"); } catch { toast("Could not copy"); }
};
$("logOpen").onclick = () => {
  const s = logs.sources.find((x) => x.id === logs.source);
  post("/api/open-folder", { which: s && !s.build && s.id !== "launcher" ? "cfg" : "logs" }).catch((e) => toast(e.message));
};

/* errors of the launcher since the page opened: badge on the Logs item */
async function pollErrors() {
  try {
    const r = await api("/api/logs/read?source=launcher&level=errors&lines=200");
    if (sessionStorage.getItem("irlmap.errSeen") === null)   // count only errors from now on
      sessionStorage.setItem("irlmap.errSeen", r.lines.length ? r.lines[r.lines.length - 1].n : 0);
    const seen = +sessionStorage.getItem("irlmap.errSeen");
    const n = r.lines.filter((l) => l.n > seen).length;
    $("errCount").hidden = !n; $("errCount").textContent = n;
    if ($("view-logs").classList.contains("active") && logs.source === "launcher" && r.lines.length) {
      sessionStorage.setItem("irlmap.errSeen", r.lines[r.lines.length - 1].n);
    }
  } catch { /* offline */ }
  setTimeout(pollErrors, 15000);
}
