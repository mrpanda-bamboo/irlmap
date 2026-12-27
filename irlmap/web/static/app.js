"use strict";
const $ = (id) => document.getElementById(id);
const api = async (url, opts = {}) => {
  const init = opts.body !== undefined
    ? { method: "POST", headers: { "Content-Type": "application/json" }, ...opts, body: JSON.stringify(opts.body) }
    : opts;
  const r = await fetch(url, init);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
};
const post = (url, body = {}) => api(url, { body });
const fmtKm = (m) => (m / 1000).toFixed(m < 10000 ? 1 : 0);
const fmtTime = (s) => { s = Math.max(0, Math.round(s)); const m = Math.floor(s / 60); return m ? `${m}:${String(s % 60).padStart(2, "0")} min` : `${s} s`; };
const hhmm = (min) => `${String(Math.floor(min / 60)).padStart(2, "0")}:${String(min % 60).padStart(2, "0")}`;
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const emptyFC = () => ({ type: "FeatureCollection", features: [] });
const lineFC = (coords) => ({ type: "FeatureCollection", features: [{ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: coords.map(([la, lo]) => [lo, la]) } }] });

function toast(msg, ms = 2800) {
  const t = $("toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), ms);
}

/* ---------- window chrome (frameless native window) ---------- */
window.addEventListener("pywebviewready", () => {
  $("tbButtons").hidden = false;
  document.body.classList.add("native");
  $("tbMin").onclick = () => window.pywebview.api.minimize();
  const MAX_ICON = `<svg viewBox="0 0 12 12"><rect x="2.5" y="2.5" width="7" height="7" rx="1.2" fill="none" stroke="currentColor" stroke-width="1.1"/></svg>`;
  const RESTORE_ICON = `<svg viewBox="0 0 12 12"><rect x="2" y="4" width="6" height="6" rx="1.1" fill="none" stroke="currentColor" stroke-width="1.1"/><path d="M4.2 4V3.1A1.1 1.1 0 0 1 5.3 2h3.6A1.1 1.1 0 0 1 10 3.1v3.6a1.1 1.1 0 0 1-1.1 1.1H8" fill="none" stroke="currentColor" stroke-width="1.1"/></svg>`;
  const setMax = (on) => {
    document.body.classList.toggle("maximized", !!on);
    $("tbMax").innerHTML = on ? RESTORE_ICON : MAX_ICON;
    $("tbMax").title = on ? "Restore" : "Maximize";
  };
  $("tbMax").onclick = async () => setMax(await window.pywebview.api.toggle_maximize());
  // dragged out of the maximised size (title bar drag): show the maximise icon again
  window.addEventListener("resize", async () => { if (document.body.classList.contains("maximized")) setMax(await window.pywebview.api.is_maximized()); });
  $("titlebar").addEventListener("mouseup", async () => { if (document.body.classList.contains("maximized")) setMax(await window.pywebview.api.is_maximized()); });
  $("tbClose").onclick = () => window.pywebview.api.close();
  // resize grips along the edges (a frameless window has no native resize border)
  for (const edge of ["n", "s", "e", "w", "ne", "nw", "se", "sw"]) {
    const g = el("div", `rz rz-${edge}`);
    g.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || document.body.classList.contains("maximized")) return;
      e.preventDefault();
      window.pywebview.api.begin_resize(edge);
    });
    document.body.appendChild(g);
  }
});
$("titlebar").addEventListener("dblclick", (e) => { if (!e.target.closest("button")) $("tbMax").click(); });

/* ---------- navigation ---------- */
function show(view) {
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
  const nav = view === "logs" ? "settings" : view;      // the logs open from the bottom of Settings
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === nav));
  document.body.dataset.view = view;
  document.dispatchEvent(new CustomEvent("irlmap:view", { detail: view }));
  if (view === "create") initMap();
  if (view === "jobs") pollJobs();
  if (view === "settings") loadSettings();
  if (view === "logs") loadLogs();
}
document.querySelectorAll("[data-view]").forEach((b) => (b.onclick = () => show(b.dataset.view)));
document.querySelectorAll("[data-goto]").forEach((b) => (b.onclick = () => show(b.dataset.goto)));

/* ---------- library ---------- */
const state = { tracks: [], selected: null, cars: null, car: null, skin: null, time: 780, weather: "clear", watching: null, generator: 0, confirmDelete: true };

async function loadTracks(selectId) {
  state.tracks = await api("/api/tracks");
  const list = $("trackList");
  list.innerHTML = "";
  for (const t of state.tracks) {
    const li = el("li");
    li.dataset.id = t.id;
    li.title = t.title;
    const img = el("img"); img.src = `/api/tracks/${t.id}/preview.png?${t.mtime}`; img.alt = "";
    const text = el("div");
    text.append(el("div", "name", t.title), el("div", "sub", t.mode === "route" ? `${fmtKm(t.length_m)} km road` : `${t.area_km2} km² area`));
    li.append(img, text);
    li.onclick = () => { selectTrack(t.id); show("library"); };
    list.appendChild(li);
  }
  $("emptyLibrary").hidden = state.tracks.length > 0;
  $("detail").hidden = state.tracks.length === 0;
  const id = selectId || state.selected || state.tracks[0]?.id;
  if (id && state.tracks.some((t) => t.id === id)) selectTrack(id);
}

function selectTrack(id) {
  const t = state.tracks.find((x) => x.id === id);
  if (!t) { loadTracks(id); return; }      // (a track built since the list was loaded)
  state.selected = id;
  document.querySelectorAll(".track-list li").forEach((li) => li.classList.toggle("active", li.dataset.id === id));
  $("heroImg").src = `/api/tracks/${id}/preview.png?${t.mtime}`;
  $("dMode").textContent = t.mode === "route" ? "Road" : "Area";
  $("dTitle").textContent = t.title;
  $("dMeta").textContent = (t.mode === "route" ? `${fmtKm(t.length_m)} km` : `${t.area_km2} km²${t.lap_m ? ` · ${fmtKm(t.lap_m)} km lap` : ""}`) + ` · built ${t.built}`;
  // tracks remember the generator that built them: offer a rebuild when a newer one makes better roads
  const gen = t.generator || 0;
  const old = state.generator && gen < state.generator;
  $("dOutdated").hidden = !old;
  if (old) $("dOutdatedText").textContent = gen
    ? `Built with generator ${gen}. Version ${state.generator} builds better roads.`
    : (t.request && t.request.mode ? `Built with an older version of irlmap. A rebuild gives it the latest road and terrain fixes.`
       : `Built with an older version of irlmap. Build it again under New Track for the latest road and terrain fixes.`);
  $("rebuildBtn").hidden = !(t.request && t.request.mode);
  $("courseBtn").hidden = false; $("courseBtn").classList.toggle("area", t.mode !== "route");
  $("courseBtn").textContent = t.mode === "route" ? "Start & finish" : "Set course";
  $("routeBtn").hidden = !(t.mode === "route" && t.request && t.request.waypoints);
  $("dRebuild").hidden = $("rebuildBtn").hidden;
  document.dispatchEvent(new CustomEvent("irlmap:track", { detail: t }));
}

async function rebuild() {
  const t = state.tracks.find((x) => x.id === state.selected);
  if (!t) return;
  try {
    const r = await post(`/api/tracks/${t.id}/rebuild`);
    toast(`Rebuilding “${t.title}”`);
    show("create"); watchJob(r.id); pollJobs();
  } catch (e) { toast(e.message, 5000); }
}
$("rebuildBtn").onclick = rebuild;
$("dRebuild").onclick = rebuild;
/* another way for a finished road: its points go back into the editor, the build replaces the track */
$("routeBtn").onclick = () => {
  const t = state.tracks.find((x) => x.id === state.selected), q = t?.request;
  if (!q?.waypoints) return;
  editJob({ title: t.title, track: t.id, params: { mode: "route", title: q.title || t.title, waypoints: q.waypoints, corridor: q.corridor_m || 250 } });
  toast("Drag the points, click on the line to add one in between, then build again.", 6000);
};
$("folderBtn").onclick = () => post("/api/open-folder", { which: `track:${state.selected}` }).catch((e) => toast(e.message));

$("deleteBtn").onclick = async () => {
  const t = state.tracks.find((x) => x.id === state.selected);
  if (!t || (state.confirmDelete && !confirm(`Delete “${t.title}”? This removes the track from Assetto Corsa.`))) return;
  await fetch(`/api/tracks/${t.id}`, { method: "DELETE" });
  state.selected = null;
  loadTracks();
};

/* time and weather */
const timeRange = $("timeRange");
timeRange.oninput = () => { state.time = +timeRange.value; $("timeVal").textContent = hhmm(state.time); };
const OLD_WEATHER = { "3_clear": "clear", "4_mid_clear": "few_clouds", "7_heavy_clouds": "overcast", "1_heavy_fog": "fog" };
async function loadWeather() {
  const all = await api("/api/weathers");
  const seg = $("weatherSeg");
  seg.innerHTML = "";
  if (!all.some((w) => w.id === state.weather)) state.weather = OLD_WEATHER[state.weather] || "clear";
  for (const { id, label } of all) {
    const b = el("button", "", label);
    b.dataset.w = id;
    b.onclick = () => { state.weather = id; [...seg.children].forEach((c) => c.classList.toggle("on", c === b)); };
    seg.appendChild(b);
  }
  [...seg.children].forEach((c) => c.classList.toggle("on", c.dataset.w === state.weather));
}

/* ---------- cars ---------- */
const CATS = [["all", "All"], ["street", "Road"], ["super", "Supercar"], ["race", "Race"], ["formula", "Formula"], ["drift", "Drift"], ["vintage", "Classic"]];
const WHEEL = {
  round: `<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8.2" fill="none" stroke="currentColor" stroke-width="2"/><circle cx="12" cy="12" r="2.2" fill="currentColor"/><path d="M4.2 11h5.6M14.2 11h5.6M12 14.2v5.6" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>`,
  formula: `<svg viewBox="0 0 24 24"><path d="M3.5 8.5c0-1.4 1-2.5 2.4-2.5h1.6l1.3 1.6h6.4L16.5 6h1.6c1.4 0 2.4 1.1 2.4 2.5v4.8c0 2.6-1.7 4.7-4.1 4.7H7.6c-2.4 0-4.1-2.1-4.1-4.7z" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linejoin="round"/><rect x="9" y="10" width="6" height="3.4" rx="0.8" fill="currentColor"/></svg>`,
};
const wheelOf = (c) => (c.category === "formula" || c.category === "race" ? "formula" : "round");
const wheelTitle = (w) => (w === "formula" ? "Formula / race wheel" : "Round wheel");
const carView = { cat: "all", q: "", locked: false, picking: null };

function setCar(car, skinId) {
  const skin = car.skins.find((s) => s.id === skinId) || car.skins[0] || { id: "", name: "" };
  state.car = car; state.skin = skin.id;
  $("carName").textContent = car.name;
  $("carSkin").textContent = skin.name || "";
  $("carImg").src = `/api/cars/${car.id}/${encodeURIComponent(skin.id)}/preview.jpg`;
  const w = wheelOf(car);
  $("carWheel").innerHTML = WHEEL[w];
  $("carWheel").title = wheelTitle(w);
}
async function ensureCars() {
  if (!state.cars) state.cars = await api("/api/cars");
  return state.cars;
}
$("carCard").onclick = async () => {
  await ensureCars();
  carView.q = ""; $("carQ").value = "";
  showCarPane();
  $("carSheet").hidden = false;
  setTimeout(() => $("carQ").focus(), 60);
};
function closeSheet() { $("carSheet").hidden = true; }
$("carClose").onclick = closeSheet;
$("carSheet").onclick = (e) => { if (e.target.id === "carSheet") closeSheet(); };
document.addEventListener("keydown", (e) => { if (e.key === "Escape") { closeSheet(); closePreview(); } });
$("carQ").oninput = (e) => { carView.q = e.target.value; renderCars(); };
$("showLocked").onchange = (e) => { carView.locked = e.target.checked; renderCars(); };

function renderCats() {
  const box = $("carCats");
  box.innerHTML = "";
  for (const [id, label] of CATS) {
    const n = state.cars.filter((c) => (id === "all" || c.category === id) && (carView.locked || c.installed)).length;
    if (!n && id !== "all") continue;
    const b = el("button", "chip" + (carView.cat === id ? " on" : ""), label);
    b.onclick = () => { carView.cat = id; renderCats(); renderCars(); };
    box.appendChild(b);
  }
}
function showCarPane() {
  $("carPane").hidden = false; $("paintPane").hidden = true; $("paintBack").hidden = true;
  $("sheetTitle").textContent = "Choose a car";
  renderCats(); renderCars();
}
function renderCars() {
  const q = carView.q.trim().toLowerCase();
  const grid = $("carGrid");
  grid.innerHTML = "";
  const list = state.cars.filter((c) => (carView.locked || c.installed)
    && (carView.cat === "all" || c.category === carView.cat)
    && (!q || `${c.name} ${c.brand} ${c.id} ${c.class || ""}`.toLowerCase().includes(q)));
  list.sort((a, b) => (b.installed - a.installed) || a.name.localeCompare(b.name));
  if (!list.length) { grid.appendChild(el("div", "grid-empty", "No cars match.")); return; }
  for (const c of list) {
    const b = el("button", "car" + (state.car?.id === c.id ? " sel" : "") + (c.installed ? "" : " locked"));
    const pic = el("div", "pic");
    const img = el("img"); img.loading = "lazy"; img.alt = "";
    img.src = `/api/cars/${c.id}/${encodeURIComponent(c.skins[0]?.id || "_")}/preview.jpg`;
    img.onerror = () => img.classList.add("missing");
    const w = wheelOf(c);
    const badge = el("span", "wheel-badge"); badge.innerHTML = WHEEL[w]; badge.title = wheelTitle(w);
    pic.append(img, badge);
    if (!c.installed) pic.appendChild(el("span", "lock", "Not owned"));
    const text = el("div", "txt");
    text.append(el("b", "", c.name), el("span", "", [c.brand, c.year, c.bhp].filter(Boolean).join(" · ")));
    b.append(pic, text);
    b.onclick = () => {
      if (!c.installed) {
        toast(`${c.name} is a DLC car you don't own yet.`);
        if (c.store) openExternal(c.store);
        return;
      }
      if (c.skins.length > 1) showPaint(c); else { setCar(c, c.skins[0]?.id); closeSheet(); }
    };
    grid.appendChild(b);
  }
}
function showPaint(car) {
  carView.picking = { car, skin: state.car?.id === car.id ? state.skin : car.skins[0].id };
  $("carPane").hidden = true; $("paintPane").hidden = false; $("paintBack").hidden = false;
  $("sheetTitle").textContent = "Paint";
  $("paintCar").textContent = car.name;
  const box = $("swatches");
  box.innerHTML = "";
  for (const s of car.skins) {
    const b = el("button", "swatch");
    b.title = s.name;
    if (s.livery) { const i = el("img"); i.loading = "lazy"; i.alt = ""; i.src = `/api/cars/${car.id}/${encodeURIComponent(s.id)}/livery.png`; b.appendChild(i); }
    else b.textContent = s.name.slice(0, 2);
    b.onclick = () => pickSkin(s.id);
    b.dataset.id = s.id;
    box.appendChild(b);
  }
  pickSkin(carView.picking.skin);
}
function pickSkin(id) {
  const { car } = carView.picking;
  const s = car.skins.find((x) => x.id === id) || car.skins[0];
  carView.picking.skin = s.id;
  $("paintPreview").src = `/api/cars/${car.id}/${encodeURIComponent(s.id)}/preview.jpg`;
  $("paintSkin").textContent = `${s.name} · ${car.skins.indexOf(s) + 1} of ${car.skins.length}`;
  [...$("swatches").children].forEach((b) => b.classList.toggle("on", b.dataset.id === s.id));
}
$("paintBack").onclick = showCarPane;
$("paintDone").onclick = () => { setCar(carView.picking.car, carView.picking.skin); closeSheet(); };
function openExternal(url) { post("/api/open", { url }).catch(() => window.open(url, "_blank")); }

/* Screen or VR, controls and the cinematic look are set in Settings; Drive uses what is saved there. */

$("driveBtn").onclick = async () => {
  if (!state.car) { $("carCard").click(); return; }
  try {
    await post("/api/launch", { track: state.selected, car: state.car.id, skin: state.skin, time: state.time,
      weather: state.weather });
    $("driveHint").textContent = "Starting Assetto Corsa …";   // (no car intro: users found it looked bad)
  } catch (e) { toast(e.message); }
};

async function pollStatus() {
  try {
    const s = await api("/api/status");
    $("driveBtn").disabled = s.running;
    if (s.running && $("driveHint").textContent.startsWith("Starting")) $("driveHint").textContent = "";
  } catch { /* offline */ }
  setTimeout(pollStatus, 3000);
}

/* ---------- create: map ---------- */
let map = null;
const create = { mode: "route", waypoints: [], markers: [], route: null, center: null, size: 2048, corridor: 250, area: null, editing: null, ideas: [] };
const SWISSIMAGE = "https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/default/current/3857/{z}/{x}/{y}.jpeg";

function initMap() {
  if (map) { setTimeout(() => map.resize(), 0); return; }
  map = new maplibregl.Map({
    container: "map",
    style: "https://vectortiles.geo.admin.ch/styles/ch.swisstopo.lightbasemap.vt/style.json",
    bounds: [[5.9, 45.8], [10.5, 47.85]],
    fitBoundsOptions: { padding: { left: 380, top: 40, right: 40, bottom: 40 } },
    attributionControl: { compact: true },
    dragRotate: false, pitchWithRotate: false,
  });
  map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
  map.on("load", () => {
    const firstSymbol = map.getStyle().layers.find((l) => l.type === "symbol")?.id;
    map.addSource("photo", { type: "raster", tileSize: 256, maxzoom: 19, attribution: "© swisstopo", tiles: [SWISSIMAGE] });
    map.addLayer({ id: "photo", type: "raster", source: "photo", layout: { visibility: "none" } }, firstSymbol);
    map.addSource("ideas", { type: "geojson", data: emptyFC() });
    map.addLayer({ id: "ideas-line", type: "line", source: "ideas", layout: { "line-join": "round", "line-cap": "round" },
      paint: { "line-color": "#bf5af2", "line-width": ["case", ["boolean", ["feature-state", "hot"], false], 7, 4], "line-opacity": 0.85 } });
    map.addSource("area", { type: "geojson", data: emptyFC() });
    map.addLayer({ id: "area-fill", type: "fill", source: "area", paint: { "fill-color": "#0a84ff", "fill-opacity": 0.1 } });
    map.addLayer({ id: "area-line", type: "line", source: "area", paint: { "line-color": "#0a84ff", "line-width": 2 } });
    map.addSource("route", { type: "geojson", data: emptyFC() });
    map.addLayer({ id: "route-casing", type: "line", source: "route", layout: { "line-join": "round", "line-cap": "round" }, paint: { "line-color": "#ffffff", "line-width": ["interpolate", ["linear"], ["zoom"], 8, 5, 15, 11] } });
    map.addLayer({ id: "route-line", type: "line", source: "route", layout: { "line-join": "round", "line-cap": "round" }, paint: { "line-color": "#0a84ff", "line-width": ["interpolate", ["linear"], ["zoom"], 8, 3, 15, 7] } });
    syncLayers();
  });
  map.on("click", (e) => {
    if (create.mode === "route") { if (!insertOnRoute(e.lngLat)) addWaypoint(e.lngLat.lat, e.lngLat.lng); }
    else setCenter(e.lngLat.lat, e.lngLat.lng);
  });
}

document.querySelectorAll("#mapStyle button").forEach((b) => (b.onclick = () => {
  document.querySelectorAll("#mapStyle button").forEach((x) => x.classList.toggle("on", x === b));
  map.setLayoutProperty("photo", "visibility", b.dataset.style === "photo" ? "visible" : "none");
}));

function setMode(mode) {
  create.mode = mode;
  document.querySelectorAll("#modeSeg button").forEach((x) => x.classList.toggle("on", x.dataset.mode === mode));
  $("routeUI").hidden = mode !== "route";
  $("areaUI").hidden = mode !== "area";
  syncLayers(); updateBuildBtn();
}
document.querySelectorAll("#modeSeg button").forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));
function setSize(size) {
  create.size = size;
  document.querySelectorAll("#sizeSeg button").forEach((x) => x.classList.toggle("on", +x.dataset.size === size));
  if (create.center) setCenter(create.center[0], create.center[1]);
}
document.querySelectorAll("#sizeSeg button").forEach((b) => (b.onclick = () => setSize(+b.dataset.size)));
function setCorridor(v) { create.corridor = v; $("corridor").value = v; $("corrVal").textContent = `${v} m`; }
$("corridor").oninput = (e) => setCorridor(+e.target.value);

function syncLayers() {
  if (!map?.getSource("route")) return;
  const route = create.mode === "route";
  map.getSource("route").setData(route && create.route ? lineFC(create.route.coords) : emptyFC());
  map.getSource("area").setData(!route && create.area ? create.area : emptyFC());
  create.markers.forEach((m) => (m.getElement().style.display = route ? "" : "none"));
  if (create.areaMarker) create.areaMarker.getElement().style.display = route ? "none" : "";
}

/* a click on the line puts a point in between instead of at the end */
function insertOnRoute(p) {
  const c = create.route?.coords;
  if (create.waypoints.length < 2 || !c || !map || create.waypoints.length >= 10) return false;
  const a = map.project([p.lng, p.lat]);
  let best = -1, bd = 12;                                   // px
  for (let i = 1; i < c.length; i++) {
    const u = map.project([c[i - 1][1], c[i - 1][0]]), v = map.project([c[i][1], c[i][0]]);
    const l2 = (v.x - u.x) ** 2 + (v.y - u.y) ** 2 || 1e-9;
    const t = Math.max(0, Math.min(1, ((a.x - u.x) * (v.x - u.x) + (a.y - u.y) * (v.y - u.y)) / l2));
    const d = Math.hypot(u.x + t * (v.x - u.x) - a.x, u.y + t * (v.y - u.y) - a.y);
    if (d < bd) { bd = d; best = i; }
  }
  if (best < 0) return false;
  let from = 0, k = 1;                                      // the leg it lies on: the points sit on the line in order
  for (; k < create.waypoints.length - 1; k++) {
    let bi = from, b = Infinity;
    for (let i = from; i < c.length; i++) { const d = dist(c[i], [create.waypoints[k].lat, create.waypoints[k].lon]); if (d < b) { b = d; bi = i; } }
    if (best <= bi) break;
    from = bi;
  }
  create.ideaRoute = null;
  create.waypoints.splice(k, 0, { lat: p.lat, lon: p.lng, label: `${p.lat.toFixed(4)}, ${p.lng.toFixed(4)}` });
  renderWaypoints();
  return true;
}
function addWaypoint(lat, lon, label) {
  if (create.waypoints.length >= 10) return toast("Up to 10 points");
  create.ideaRoute = null;
  create.waypoints.push({ lat, lon, label: label || `${lat.toFixed(4)}, ${lon.toFixed(4)}` });
  renderWaypoints();
}
function renderWaypoints() {
  create.markers.forEach((m) => m.remove());
  create.markers = map ? create.waypoints.map((w, i) => {
    const e = el("div");
    const last = i === create.waypoints.length - 1 && i > 0;
    e.className = "wp-marker" + (i === 0 ? " start" : last ? " end" : "");
    e.textContent = i === 0 ? "A" : last ? "B" : i;
    const m = new maplibregl.Marker({ element: e, draggable: true }).setLngLat([w.lon, w.lat]).addTo(map);
    m.on("dragend", () => { create.ideaRoute = null; const p = m.getLngLat(); Object.assign(w, { lat: p.lat, lon: p.lng, label: `${p.lat.toFixed(4)}, ${p.lng.toFixed(4)}` }); renderWaypoints(); });
    e.addEventListener("click", (ev) => ev.stopPropagation());
    return m;
  }) : [];
  const ol = $("wpList");
  ol.innerHTML = "";
  create.waypoints.forEach((w, i) => {
    const li = el("li");
    const last = i === create.waypoints.length - 1 && i > 0;
    const x = el("button", "x", "×"); x.title = "Remove";
    x.onclick = () => { create.waypoints.splice(i, 1); create.ideaRoute = null; renderWaypoints(); };
    li.append(el("span", "badge", i === 0 ? "A" : last ? "B" : String(i)), el("span", "lbl", w.label), x);
    ol.appendChild(li);
  });
  $("routeHelp").hidden = create.waypoints.length >= 2;
  computeRoute();
}

let routeSeq = 0;
async function computeRoute() {
  const seq = ++routeSeq;
  create.route = create.ideaRoute || null; syncLayers(); updateBuildBtn();
  $("routeStats").hidden = true;
  if (create.waypoints.length < 2) return;
  $("rsKm").textContent = create.route ? fmtKm(create.route.length_m) : "…";
  $("rsMin").textContent = create.route ? Math.max(1, Math.round(create.route.duration_s / 60)) : "…";
  $("routeStats").hidden = false;
  try {
    const r = await post("/api/route", { waypoints: create.waypoints.map((w) => [w.lat, w.lon]) });
    if (seq !== routeSeq) return;
    create.route = r;
    $("rsKm").textContent = fmtKm(r.length_m);
    $("rsMin").textContent = Math.max(1, Math.round(r.duration_s / 60));
    if (r.length_m > 30000) toast("The route is longer than 30 km. Please shorten it.");
    syncLayers(); updateBuildBtn();
  } catch (e) {
    if (seq !== routeSeq) return;
    if (!create.route) $("routeStats").hidden = true;
    toast(e.message, 4200);
  }
}

async function setCenter(lat, lon) {
  create.center = [lat, lon];
  const r = await api(`/api/footprint?lat=${lat}&lon=${lon}&size=${create.size}`);
  const ring = [...r.corners, r.corners[0]];
  create.area = { type: "FeatureCollection", features: [{ type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [ring] } }] };
  if (map) {
    if (!create.areaMarker) {
      const e = el("div", "wp-marker start");
      create.areaMarker = new maplibregl.Marker({ element: e }).setLngLat([lon, lat]).addTo(map);
    } else create.areaMarker.setLngLat([lon, lat]);
  }
  syncLayers(); updateBuildBtn();
}

function updateBuildBtn() {
  const ok = create.mode === "route" ? create.route && create.route.length_m <= 30000 : !!create.center;
  $("buildBtn").disabled = !ok;
  $("createPreviewBtn").disabled = !ok;
  $("buildBtn").textContent = create.editing ? (create.editing.track ? "Build again" : "Update build") : "Build track";
}

function clearCreate() {
  create.ideaRoute = null;
  create.waypoints = []; renderWaypoints();
  create.center = null; create.area = null;
  if (create.areaMarker) { create.areaMarker.remove(); create.areaMarker = null; }
  $("title").value = "";
  setEditing(null);
  syncLayers(); updateBuildBtn();
}
$("resetBtn").onclick = clearCreate;

/* search */
let searchTimer = 0, searchSeq = 0, sugIndex = -1, sugItems = [];
$("q").addEventListener("input", () => {
  clearTimeout(searchTimer);
  const q = $("q").value.trim();
  if (q.length < 2) { sugItems = []; renderSuggest(); return; }
  searchTimer = setTimeout(async () => {
    const seq = ++searchSeq;
    try {
      const hits = await api(`/api/search?q=${encodeURIComponent(q)}`);
      if (seq !== searchSeq) return;
      sugItems = hits; sugIndex = -1; renderSuggest();
    } catch { /* ignore */ }
  }, 220);
});
function renderSuggest() {
  const ul = $("suggest");
  ul.innerHTML = "";
  sugItems.forEach((h, i) => {
    const li = el("li", i === sugIndex ? "sel" : "", h.label);
    if (h.detail) li.appendChild(el("small", "", h.detail));
    li.onmousedown = (e) => { e.preventDefault(); pickSuggestion(h); };
    ul.appendChild(li);
  });
}
$("q").addEventListener("keydown", (e) => {
  if (!sugItems.length) return;
  if (e.key === "ArrowDown") { sugIndex = (sugIndex + 1) % sugItems.length; renderSuggest(); e.preventDefault(); }
  else if (e.key === "ArrowUp") { sugIndex = (sugIndex - 1 + sugItems.length) % sugItems.length; renderSuggest(); e.preventDefault(); }
  else if (e.key === "Enter") { pickSuggestion(sugItems[Math.max(0, sugIndex)]); e.preventDefault(); }
  else if (e.key === "Escape") { sugItems = []; renderSuggest(); }
});
$("q").addEventListener("blur", () => setTimeout(() => { sugItems = []; renderSuggest(); }, 150));
function pickSuggestion(h) {
  const name = h.label;
  $("q").value = ""; sugItems = []; renderSuggest();
  map.flyTo({ center: [h.lon, h.lat], zoom: create.mode === "area" ? 13 : 12.5, speed: 1.4 });
  if (create.mode === "route") addWaypoint(h.lat, h.lon, name);
  else setCenter(h.lat, h.lon);
  if (!$("title").value) $("title").value = name;
}

/* road ideas near a place the user types (a PC has no reliable location of its own) */
async function placeFor(q) {
  q = q.trim();
  if (q.length < 2) {
    const c = map.getCenter();
    return map.getZoom() >= 9 ? { lat: c.lat, lon: c.lng, name: "the map centre" } : null;
  }
  const hits = await api(`/api/search?q=${encodeURIComponent(q)}`);
  return hits.length ? { lat: hits[0].lat, lon: hits[0].lon, name: hits[0].name || q } : null;
}
$("ideasPlace").addEventListener("keydown", (e) => { if (e.key === "Enter") $("ideasBtn").click(); });
$("ideasBtn").onclick = async () => {
  // first click: ask where (the field appears); the next click (or Enter) looks for roads there
  if ($("ideasPlace").hidden) {
    $("ideasPlace").hidden = false;
    $("ideasBtn").textContent = "Suggest";
    $("ideasPlace").focus();
    return;
  }
  const box = $("ideas");
  box.hidden = false;
  box.innerHTML = "";
  box.appendChild(el("div", "ideas-wait", "Finding the place …"));
  $("ideasBtn").disabled = true;
  try {
    const here = await placeFor($("ideasPlace").value);
    if (!here) { box.innerHTML = ""; box.appendChild(el("div", "ideas-wait", "Type a town or village in Switzerland, e.g. Glarus.")); return; }
    box.firstChild.textContent = `Looking for good roads near ${here.name} …`;
    const ideas = await api(`/api/suggest?lat=${here.lat}&lon=${here.lon}`);
    create.ideas = ideas;
    box.innerHTML = "";
    if (!ideas.length) { box.appendChild(el("div", "ideas-wait", `No interesting roads found near ${here.name}.`)); return; }
    map.getSource("ideas").setData({ type: "FeatureCollection", features: ideas.map((d, i) => ({ type: "Feature", id: i, properties: {}, geometry: { type: "LineString", coordinates: d.line.map(([la, lo]) => [lo, la]) } })) });
    const b = new maplibregl.LngLatBounds();
    ideas.forEach((d) => d.line.forEach(([la, lo]) => b.extend([lo, la])));
    map.fitBounds(b, { padding: { left: 400, top: 60, right: 60, bottom: 60 }, duration: 900 });
    ideas.forEach((d, i) => {
      const card = el("button", "idea");
      const head = el("div", "idea-head");
      head.append(el("b", "", d.name), el("span", "num", `${d.km} km`));
      const facts = el("div", "idea-facts", `${d.why} · ${Math.max(d.climb, d.descent)} m up/down · ${d.away_km} km away`);
      card.append(head, facts);
      card.onmouseenter = () => map.setFeatureState({ source: "ideas", id: i }, { hot: true });
      card.onmouseleave = () => map.setFeatureState({ source: "ideas", id: i }, { hot: false });
      card.onclick = () => useIdea(d);
      box.appendChild(card);
    });
  } catch (e) {
    box.innerHTML = ""; box.appendChild(el("div", "ideas-wait", e.message));
  } finally { $("ideasBtn").disabled = false; }
};
function useIdea(d) {
  setMode("route");
  // the suggestion's own line is a usable route straight away: routing the waypoints over the
  // road graph takes up to a minute the first time, and Build track stayed grey until then
  const km = d.line.reduce((a, p, i) => i ? a + dist(d.line[i - 1], p) : 0, 0);
  create.ideaRoute = { coords: d.line, length_m: km, duration_s: km / 13 };
  create.waypoints = [];
  d.waypoints.forEach(([la, lo], i) => create.waypoints.push({ lat: la, lon: lo, label: i === 0 ? `${d.name} start` : i === d.waypoints.length - 1 ? `${d.name} end` : `${d.name} ${i}` }));
  $("title").value = d.name;
  $("ideas").hidden = true;
  map.getSource("ideas").setData(emptyFC());
  renderWaypoints();
}

/* ---------- 3D preview ---------- */
let map3d = null, p3d = null;
const DEM = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png";
const dist = (a, b) => { const k = Math.PI / 180, x = (b[1] - a[1]) * k * Math.cos((a[0] + b[0]) * k / 2), y = (b[0] - a[0]) * k; return Math.hypot(x, y) * 6371000; };
const bearing = (a, b) => { const k = Math.PI / 180; return Math.atan2((b[1] - a[1]) * Math.cos(a[0] * k), b[0] - a[0]) / k; };

function openPreview({ title, route, area, center }) {
  $("preview3d").hidden = false;
  $("p3dTitle").textContent = title;
  const cum = [0];
  if (route) for (let i = 1; i < route.length; i++) cum.push(cum[i - 1] + dist(route[i - 1], route[i]));
  p3d = { route, cum, area, center, pos: 0, playing: false, last: 0, orbit: 0 };
  $("p3dBar").hidden = false;
  const style = {
    version: 8,
    sources: {
      photo: { type: "raster", tiles: [SWISSIMAGE], tileSize: 256, maxzoom: 19, attribution: "© swisstopo" },
      dem: { type: "raster-dem", tiles: [DEM], tileSize: 256, maxzoom: 14, encoding: "terrarium", attribution: "Terrain: Mapzen / AWS" },
      route: { type: "geojson", data: route ? lineFC(route) : emptyFC() },
      area: { type: "geojson", data: area || emptyFC() },
    },
    layers: [
      { id: "bg", type: "background", paint: { "background-color": "#9fb7cc" } },
      { id: "photo", type: "raster", source: "photo" },
      { id: "area", type: "line", source: "area", paint: { "line-color": "#ffd60a", "line-width": 2.5, "line-dasharray": [2, 1.5] } },
      { id: "route", type: "line", source: "route", layout: { "line-join": "round", "line-cap": "round" }, paint: { "line-color": "#ffd60a", "line-width": 3, "line-opacity": 0.75 } },
    ],
    terrain: { source: "dem", exaggeration: 1.0 },
  };
  if (map3d) map3d.remove();
  map3d = new maplibregl.Map({ container: "map3d", style, center: [center[1], center[0]], zoom: 14, pitch: 70, maxPitch: 85, attributionControl: { compact: true } });
  map3d.on("load", () => { setPreviewPos(0); });
  $("p3dPos").value = 0;
}
function pointAt(s) {
  const { route, cum } = p3d;
  s = Math.max(0, Math.min(cum.at(-1), s));
  let i = 1; while (i < cum.length - 1 && cum[i] < s) i++;
  const f = (s - cum[i - 1]) / Math.max(1e-6, cum[i] - cum[i - 1]);
  return [route[i - 1][0] + f * (route[i][0] - route[i - 1][0]), route[i - 1][1] + f * (route[i][1] - route[i - 1][1])];
}
function setPreviewPos(frac) {
  if (!map3d || !p3d) return;
  p3d.pos = frac;
  if (p3d.route && p3d.cum.at(-1) > 50) {
    const s = frac * p3d.cum.at(-1);
    const here = pointAt(s), ahead = pointAt(s + 160), focus = pointAt(s + 60);
    map3d.jumpTo({ center: [focus[1], focus[0]], bearing: bearing(here, ahead), pitch: 74, zoom: 16.4 });
    $("p3dKm").textContent = `${(s / 1000).toFixed(1)} km`;
  } else {
    map3d.jumpTo({ center: [p3d.center[1], p3d.center[0]], bearing: frac * 360, pitch: 66, zoom: 14.2 });
    $("p3dKm").textContent = `${Math.round(frac * 360)}°`;
  }
  $("p3dPos").value = Math.round(frac * 1000);
}
$("p3dPos").oninput = (e) => { p3d.playing = false; setPlayIcon(); setPreviewPos(+e.target.value / 1000); };
function setPlayIcon() {
  $("p3dPlay").innerHTML = p3d?.playing
    ? `<svg viewBox="0 0 24 24"><rect x="7" y="6" width="3.6" height="12" rx="1" fill="currentColor"/><rect x="13.4" y="6" width="3.6" height="12" rx="1" fill="currentColor"/></svg>`
    : `<svg viewBox="0 0 24 24"><path d="M8 5.5v13l10.5-6.5z" fill="currentColor"/></svg>`;
}
$("p3dPlay").onclick = () => {
  if (!p3d) return;
  p3d.playing = !p3d.playing; setPlayIcon();
  if (p3d.pos >= 0.999) p3d.pos = 0;
  p3d.last = performance.now();
  const step = (t) => {
    if (!p3d?.playing || $("preview3d").hidden) return;
    const dt = Math.min(0.1, (t - p3d.last) / 1000); p3d.last = t;
    const total = p3d.route ? p3d.cum.at(-1) : 0;
    const next = p3d.pos + (total > 50 ? dt * 70 / total : dt / 40);   // 70 m/s along the road, 40 s per orbit
    setPreviewPos(Math.min(1, next));
    if (next >= 1) { p3d.playing = false; setPlayIcon(); return; }
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
};
function closePreview() { if (p3d) p3d.playing = false; $("preview3d").hidden = true; }
$("p3dClose").onclick = closePreview;

$("preview3dBtn").onclick = async () => {
  const t = state.tracks.find((x) => x.id === state.selected);
  if (!t) return;
  const meta = await api(`/api/tracks/${t.id}/meta`);
  const area = meta.bounds?.length ? { type: "FeatureCollection", features: [{ type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [[...meta.bounds, meta.bounds[0]]] } }] } : null;
  openPreview({ title: t.title, route: meta.route?.length > 1 ? meta.route : null, area, center: [meta.lat, meta.lon] });
  setPlayIcon();
};
$("createPreviewBtn").onclick = () => {
  const title = $("title").value.trim() || "New track";
  if (create.mode === "route" && create.route) {
    const r = create.route.coords;
    openPreview({ title, route: r, area: null, center: r[Math.floor(r.length / 2)] });
  } else if (create.center) openPreview({ title, route: null, area: create.area, center: create.center });
  setPlayIcon();
};

/* ---------- builds ---------- */
function setEditing(job) {
  create.editing = job;
  $("editingBanner").hidden = !job;
  if (job) $("editingTitle").textContent = job.title;
  updateBuildBtn();
}
$("editCancel").onclick = () => setEditing(null);

$("buildBtn").onclick = async () => {
  const title = $("title").value.trim() || (create.mode === "route" && create.waypoints.length ? `${create.waypoints[0].label} – ${create.waypoints.at(-1).label}` : "New track");
  const body = create.mode === "route"
    ? { mode: "route", title, waypoints: create.waypoints.map((w) => [w.lat, w.lon]), corridor: create.corridor }
    : { mode: "area", title, center: create.center, size: create.size };
  try {
    const { id } = create.editing?.id ? await post(`/api/job/${create.editing.id}/edit`, body) : await post("/api/build", body);
    if (create.editing) toast(create.editing.track ? "Building the changed road" : "Build updated");
    setEditing(null);
    watchJob(id);
  } catch (e) { toast(e.message); }
};

function editJob(job) {
  const p = job.params;
  show("create");
  clearCreate();
  setTimeout(() => {
    setMode(p.mode);
    $("title").value = p.title || job.title;
    if (p.mode === "route") {
      setCorridor(+p.corridor || 250);
      create.ideaRoute = null;
      p.waypoints.forEach(([la, lo], i) => create.waypoints.push({ lat: la, lon: lo, label: i === 0 ? "Start" : i === p.waypoints.length - 1 ? "Finish" : `Stop ${i}` }));
      renderWaypoints();
      const b = new maplibregl.LngLatBounds(); p.waypoints.forEach(([la, lo]) => b.extend([lo, la]));
      map.fitBounds(b, { padding: { left: 420, top: 80, right: 80, bottom: 80 }, maxZoom: 14 });
    } else {
      setSize(+p.size || 2048);
      setCenter(p.center[0], p.center[1]);
      map.flyTo({ center: [p.center[1], p.center[0]], zoom: 13 });
    }
    setEditing(job);
  }, 50);
}

function jobAction(id, action) { return post(`/api/job/${id}/${action}`).then(pollJobs).catch((e) => toast(e.message)); }

function statusText(j) {
  if (j.status === "queued") return "Waiting for the current build";
  if (j.status === "running") return j.paused ? "Paused" : j.label;
  if (j.status === "done") return `Ready · built in ${fmtTime(j.elapsed)}`;
  if (j.status === "error") return j.error || "Failed";
  return "Cancelled";
}

let jobsTimer = 0;
async function pollJobs() {
  clearTimeout(jobsTimer);
  let list = [];
  try { list = await api("/api/jobs"); } catch { /* offline */ }
  const active = list.filter((j) => j.status === "queued" || j.status === "running").length;
  $("jobCount").hidden = !active; $("jobCount").textContent = active;
  // a build that finished while nobody watched it: put the new track into the list
  const done = list.filter((j) => j.status === "done" && j.track).map((j) => j.id);
  if (state.jobsDone && done.some((id) => !state.jobsDone.includes(id))) loadTracks();
  state.jobsDone = done;
  renderJobs(list);
  if (active || $("view-jobs").classList.contains("active")) jobsTimer = setTimeout(pollJobs, 1200);
}
function renderJobs(list) {
  const box = $("jobList");
  box.innerHTML = "";
  $("noJobs").hidden = list.length > 0;
  for (const j of list.slice().reverse()) {
    const row = el("div", `job ${j.status}${j.paused ? " paused" : ""}`);
    const head = el("div", "job-head");
    const text = el("div", "job-text");
    text.append(el("div", "job-title", j.title), el("div", "job-label", statusText(j)));
    head.append(text, el("div", "job-pct num", j.status === "running" || j.status === "queued" ? `${Math.round(j.progress * 100)} %` : ""));
    const bar = el("div", "bar"); const fill = el("div", "fill"); fill.style.width = `${Math.max(2, j.progress * 100)}%`; bar.appendChild(fill);
    const btns = el("div", "job-btns");
    const add = (label, fn, cls = "") => { const b = el("button", `btn small ${cls}`, label); b.onclick = fn; btns.appendChild(b); };
    if (j.status === "running") add(j.paused ? "Resume" : "Pause", () => jobAction(j.id, j.paused ? "resume" : "pause"), "tinted");
    if (j.status === "running" || j.status === "queued") {
      add("Edit", () => editJob(j), "tinted");
      add("Cancel", () => jobAction(j.id, "cancel"), "danger");
    }
    if (j.status === "done") {
      add("Drive", () => { selectTrack(j.track); show("library"); }, "primary");
      add("Dismiss", () => jobAction(j.id, "dismiss"), "tinted");
    }
    if (j.status === "error") {
      add("Edit and retry", () => editJob(j), "tinted");
      add("Dismiss", () => jobAction(j.id, "dismiss"), "tinted");
    }
    row.append(head);
    if (j.status !== "done" && j.status !== "cancelled") row.append(bar);
    row.append(btns);
    box.appendChild(row);
  }
}

/* The time left counts down by itself between two estimates and only jumps when the estimate
   really changed (more than 20 % or 45 s), so it does not flicker up and down. */
const etaView = { id: null, shown: null, at: 0 };
function smoothEta(j) {
  if (j.status !== "running" || j.paused || j.eta == null || j.elapsed < 8) { etaView.at = 0; return null; }
  const now = performance.now() / 1000;
  if (etaView.id !== j.id || etaView.shown == null || !etaView.at) {
    Object.assign(etaView, { id: j.id, shown: j.eta, at: now });
    return etaView.shown;
  }
  let shown = Math.max(0, etaView.shown - (now - etaView.at));
  const diff = j.eta - shown;
  if (Math.abs(diff) > Math.max(45, 0.2 * shown)) shown += diff * 0.5;
  else shown += diff * 0.05;
  Object.assign(etaView, { shown, at: now });
  return shown;
}
function fmtLeft(s) {
  if (s < 50) return "less than a minute";
  if (s < 90) return "1 min";
  if (s < 3600) return `${Math.round(s / 60)} min`;
  return `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`;
}

function watchJob(id) {
  state.watching = id;
  const card = $("progressCard");
  card.hidden = false; card.classList.remove("done", "error", "cancelled");
  $("pcActions").hidden = true;
  pollJobs();
  const tick = async () => {
    if (state.watching !== id) return;
    let j;
    try { j = await api(`/api/job/${id}`); } catch { return setTimeout(tick, 1500); }
    $("pcTitle").textContent = j.status === "done" ? `“${j.title}” is ready` : j.status === "error" ? "Build failed"
      : j.status === "cancelled" ? "Build cancelled" : `Building “${j.title}”`;
    $("pcLabel").textContent = statusText(j);
    $("pcPct").textContent = `${Math.round(j.progress * 100)} %`;
    $("pcFill").style.width = `${Math.max(2, j.progress * 100)}%`;
    const left = smoothEta(j);
    const eta = left != null ? ` · about ${fmtLeft(left)} left` : "";
    $("pcTime").textContent = j.status === "queued" ? "" : `${fmtTime(j.elapsed)}${eta}`;
    $("pcLog").textContent = j.log.join("\n");
    $("pcPause").textContent = j.paused ? "Resume" : "Pause";
    $("pcPause").hidden = j.status !== "running";
    $("pcCancel").hidden = !(j.status === "running" || j.status === "queued");
    card.classList.toggle("paused", !!j.paused);
    if (["done", "error", "cancelled"].includes(j.status)) {
      card.classList.add(j.status);
      $("pcActions").hidden = false;
      $("pcDrive").hidden = j.status !== "done";
      if (j.status === "done") { state.lastBuilt = j.track; loadTracks(j.track); }
      pollJobs();
      return;
    }
    setTimeout(tick, 700);
  };
  $("pcPause").onclick = async () => { const j = await api(`/api/job/${id}`); jobAction(id, j.paused ? "resume" : "pause"); };
  $("pcCancel").onclick = () => jobAction(id, "cancel");
  tick();
}
$("logToggle").onclick = () => ($("pcLog").hidden = !$("pcLog").hidden);
$("pcClose").onclick = () => { $("progressCard").hidden = true; state.watching = null; };
$("pcDrive").onclick = () => { if (!state.lastBuilt) return; $("progressCard").hidden = true; selectTrack(state.lastBuilt); show("library"); };

/* ---------- start ---------- */
(async function init() {
  const [s, about] = await Promise.all([api("/api/settings"), api("/api/about").catch(() => null)]);
  applyAppearance(s);
  state.confirmDelete = s.confirm_delete !== false;
  if (about) { state.generator = about.generator; $("appVersion").textContent = `irlmap ${about.version}`; }
  setCorridor(+s.corridor || 250);
  setSize(+s.area_size || 2048);
  state.time = s.time || 780; state.weather = s.weather || "clear";
  if (!s.ac_found) $("driveHint").textContent = "Assetto Corsa was not found. Choose its folder in Settings > Assetto Corsa.";
  timeRange.value = state.time; timeRange.oninput();
  loadWeather();
  await loadTracks();
  if (!state.tracks.length || s.start_view === "create") show("create");
  if (["settings", "jobs", "logs"].includes(location.hash.slice(1))) show(location.hash.slice(1));
  const cars = (await ensureCars()).filter((c) => c.installed);
  const c = cars.find((x) => x.id === s.car) || cars.find((x) => x.id === "ks_toyota_gt86") || cars[0];
  if (c) setCar(c, s.skin);
  pollStatus();
  pollErrors();
  const active = await api("/api/jobs/active");
  if (active.id) { show("create"); watchJob(active.id); }
  pollJobs();
})();


/* ---------- start / finish picked on the map (the timer and the arches in game use them) ---------- */
const ce = { map: null, track: null, route: null, start: null, finish: null, via: [], free: false, marks: {}, asked: 0, ok: true };
function snapRoute(ll) {
  let best = 0, bd = Infinity;
  ce.route.forEach((p, i) => { const d = dist(p, ll); if (d < bd) { bd = d; best = i; } });
  return best;
}
async function ceWay() {          // an area: the way between the flags is found by the launcher
  const n = ++ce.asked;
  try {
    const c = await post(`/api/tracks/${ce.track}/course`, { start: ce.start, finish: ce.finish, via: ce.via.map((v) => v.ll), preview: true });
    if (n !== ce.asked) return;
    ce.ok = true; ce.route = c.route_ll; ce.start = c.start_ll; ce.finish = c.finish_ll;
    for (const k of ["start", "finish"]) ce.marks[k]?.setLngLat([ce[k][1], ce[k][0]]);
    ce.map.getSource("part")?.setData(lineFC(c.route_ll));
    $("ceLen").textContent = `${(c.length / 1000).toFixed(1)} km`;
  } catch (e) {
    if (n !== ce.asked) return;
    ce.ok = false; ce.map.getSource("part")?.setData(emptyFC()); $("ceLen").textContent = "–"; toast(e.message, 4500);
  }
}
function ceLength() {
  const a = snapRoute(ce.start), b = snapRoute(ce.finish);
  let m = 0;
  for (let i = Math.min(a, b) + 1; i <= Math.max(a, b); i++) m += dist(ce.route[i - 1], ce.route[i]);
  $("ceLen").textContent = `${(m / 1000).toFixed(1)} km`;
  const part = ce.route.slice(Math.min(a, b), Math.max(a, b) + 1);
  ce.map.getSource("part")?.setData(lineFC(part.length > 1 ? part : [ce.route[0], ce.route[0]]));
}
/* points the way has to pass (areas): click on the way or a street to add one, drag it, click it to remove it */
function ceVia(ll, at = ce.via.length) {
  const e = el("div", "ce-via"), v = { ll };
  e.title = "Drag to change the way, click to remove";
  v.mark = new maplibregl.Marker({ element: e, draggable: true }).setLngLat([ll[1], ll[0]]).addTo(ce.map);
  let moved = false;
  v.mark.on("dragstart", () => { moved = true; });
  v.mark.on("dragend", () => { const p = v.mark.getLngLat(); v.ll = [p.lat, p.lng]; ceWay(); setTimeout(() => { moved = false; }, 60); });
  e.addEventListener("click", (ev) => { ev.stopPropagation(); if (moved) return; v.mark.remove(); ce.via.splice(ce.via.indexOf(v), 1); ceWay(); });
  ce.via.splice(at, 0, v);
}
function ceClick(ll) {
  if (ce.via.length >= 20 || !ce.route?.length) return;
  const i = snapRoute(ll);                                   // before the first point that comes later on the way
  let at = ce.via.findIndex((v) => snapRoute(v.ll) > i);
  ceVia(ll, at < 0 ? ce.via.length : at); ceWay();
}
function flag(cls) { const d = el("div", `ce-flag ${cls}`); return d; }
async function openCourse() {
  const t = state.tracks.find((x) => x.id === state.selected);
  let c;
  try { c = await api(`/api/tracks/${t.id}/course`); } catch (e) { toast(e.message, 4500); return; }
  ce.track = t.id; ce.route = c.route_ll; ce.start = c.start_ll; ce.finish = c.finish_ll;
  ce.free = !!c.free; ce.marks = {}; ce.via = []; ce.ok = true; ce.asked++;
  if (t.mode !== "route" && !ce.free) { toast("Rebuild this area to set start and finish.", 4500); return; }
  $("ceHelp").textContent = ce.free
    ? "Drag the flags to any street. Click a street to send the way through it, drag a point to move it, click it to remove it. Without a course an area has no start, no finish and no ideal line."
    : "Drag the green flag to the start and the chequered flag to the finish. In the game you drive through an arch at both.";
  $("ceReset").textContent = ce.free ? "No course" : "Whole road";
  $("ceReset").hidden = ce.free && !c.set;
  $("courseEdit").hidden = false;
  $("ceTitle").textContent = t.title;
  if (ce.map) ce.map.remove();
  ce.map = new maplibregl.Map({ container: "mapCourse", attributionControl: { compact: true }, style: {
    version: 8,
    sources: { photo: { type: "raster", tiles: [SWISSIMAGE], tileSize: 256, maxzoom: 19, attribution: "© swisstopo" },
      route: { type: "geojson", data: ce.free ? emptyFC() : lineFC(ce.route) }, part: { type: "geojson", data: emptyFC() } },
    layers: [{ id: "photo", type: "raster", source: "photo" },
      { id: "route", type: "line", source: "route", layout: { "line-join": "round", "line-cap": "round" }, paint: { "line-color": "#ffffff", "line-width": 4, "line-opacity": 0.55 } },
      { id: "part", type: "line", source: "part", layout: { "line-join": "round", "line-cap": "round" }, paint: { "line-color": "#ffd60a", "line-width": 5 } }],
  } });
  const b = new maplibregl.LngLatBounds();
  [...ce.route, ce.start, ce.finish].forEach(([la, lo]) => b.extend([lo, la]));
  ce.map.fitBounds(b, { padding: 90, duration: 0 });
  ce.map.on("load", () => {
    for (const which of ["start", "finish"]) {
      const m = new maplibregl.Marker({ element: flag(which), draggable: true, anchor: "bottom" }).setLngLat([ce[which][1], ce[which][0]]).addTo(ce.map);
      ce.marks[which] = m;
      if (ce.free) { m.on("dragend", () => { const p = m.getLngLat(); ce[which] = [p.lat, p.lng]; ceWay(); }); continue; }
      m.on("drag", () => { const p = m.getLngLat(); ce[which] = [p.lat, p.lng]; ceLength(); });
      m.on("dragend", () => { const i = snapRoute(ce[which]); ce[which] = ce.route[i]; m.setLngLat([ce[which][1], ce[which][0]]); ceLength(); });
    }
    if (ce.free) {
      (c.via_ll || []).forEach((p) => ceVia(p));
      ce.map.on("click", (ev) => ceClick([ev.lngLat.lat, ev.lngLat.lng]));
      ceWay();
    } else ceLength();
  });
}
$("courseBtn").onclick = openCourse;
$("ceClose").onclick = () => { $("courseEdit").hidden = true; };
$("ceSave").onclick = async () => {
  if (!ce.ok) { toast("There is no way by car between these two places."); return; }
  try {
    await post(`/api/tracks/${ce.track}/course`, { start: ce.start, finish: ce.finish, via: ce.via.map((v) => v.ll) });
    $("courseEdit").hidden = true; toast("Start and finish saved. The arches are there at your next drive.");
  } catch (e) { toast(e.message, 4500); }
};
$("ceReset").onclick = async () => {
  try {
    await post(`/api/tracks/${ce.track}/course`, { reset: true });
    $("courseEdit").hidden = true; toast(ce.free ? "Course removed: no start, no finish, no ideal line." : "Start and finish: the whole road");
  } catch (e) { toast(e.message, 4500); }
};
