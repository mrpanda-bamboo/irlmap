"use strict";
/* Launcher looks "Telemetry" (4b) and "Liquid Glass" (5b): the selected track on SWISSIMAGE over 3D terrain,
   either full window behind glass panels or as the big figure of the track page, plus (Telemetry) the road
   profile from the built road. Classic keeps the old page; nothing here runs then. Uses app.js helpers. */

const LOOK = { map: null, track: null, meta: {}, profile: {}, cum: null, token: 0 };
const LOOK_DEM = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png";
const LOOK_PHOTO = "https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/default/current/3857/{z}/{x}/{y}.jpeg";
const lookName = () => document.documentElement.dataset.look || "classic";
const svgNS = "http://www.w3.org/2000/svg";

function lookStyle(look) {
  const tele = look === "telemetry";
  return {
    version: 8,
    sources: {
      photo: { type: "raster", tiles: [LOOK_PHOTO], tileSize: 256, minzoom: 7, maxzoom: 19, attribution: "© swisstopo SWISSIMAGE" },
      dem: { type: "raster-dem", tiles: [LOOK_DEM], tileSize: 256, maxzoom: 14, encoding: "terrarium", attribution: "Terrain: Mapzen / AWS" },
      shade: { type: "raster-dem", tiles: [LOOK_DEM], tileSize: 256, maxzoom: 14, encoding: "terrarium" },
      route: { type: "geojson", data: emptyFC() },
      part: { type: "geojson", data: emptyFC() },
      flags: { type: "geojson", data: emptyFC() },
      ends: { type: "geojson", data: emptyFC() },
      cursor: { type: "geojson", data: emptyFC() },
    },
    layers: [
      { id: "bg", type: "background", paint: { "background-color": tele ? "#14171B" : "#DFE7EE" } },
      { id: "photo", type: "raster", source: "photo", paint: { "raster-saturation": tele ? -0.15 : 0.05, "raster-contrast": tele ? 0.08 : 0.04 } },
      { id: "shade", type: "hillshade", source: "shade", paint: { "hillshade-exaggeration": 0.35, "hillshade-shadow-color": "#1b2633", "hillshade-highlight-color": "#ffffff" } },
      { id: "area", type: "line", source: "route", filter: ["==", ["geometry-type"], "Polygon"],
        paint: { "line-color": tele ? "#E6E9ED" : "#ffffff", "line-width": 2, "line-dasharray": [2, 1.5] } },
      { id: "route-casing", type: "line", source: "route", filter: ["==", ["geometry-type"], "LineString"], layout: { "line-join": "round", "line-cap": "round" },
        paint: { "line-color": tele ? "#0F1215" : "#ffffff", "line-width": tele ? 6 : 7, "line-opacity": 0.85 } },
      { id: "route", type: "line", source: "route", filter: ["==", ["geometry-type"], "LineString"], layout: { "line-join": "round", "line-cap": "round" },
        paint: { "line-color": tele ? "#E6E9ED" : "#0A5FCC", "line-width": tele ? 3 : 3.5 } },
      { id: "part", type: "line", source: "part", layout: { "line-join": "round", "line-cap": "round" },
        paint: { "line-color": tele ? "#F0A35E" : "#ffd60a", "line-width": tele ? 3.5 : 4.5 } },
      { id: "flags", type: "symbol", source: "flags", layout: { "icon-image": ["get", "k"], "icon-anchor": "bottom-left", "icon-offset": [-3, 0],
        "icon-allow-overlap": true, "icon-ignore-placement": true } },
      { id: "ends", type: "circle", source: "ends", filter: ["==", ["get", "k"], "none"],
        paint: { "circle-radius": 5, "circle-color": ["match", ["get", "k"], "start", "#30d158", "#14171B"], "circle-stroke-color": "#fff", "circle-stroke-width": 2 } },
      { id: "cursor", type: "circle", source: "cursor",
        paint: { "circle-radius": 7, "circle-color": "#F0A35E", "circle-stroke-color": "#14171B", "circle-stroke-width": 2 } },
    ],
    terrain: { source: "dem", exaggeration: tele ? 1.35 : 1.2 },
    sky: { "sky-color": tele ? "#1c2530" : "#a9c8e6", "horizon-color": tele ? "#2c3642" : "#e4edf4", "fog-color": tele ? "#232b34" : "#e4edf4",
      "sky-horizon-blend": 0.6, "horizon-fog-blend": 0.7, "fog-ground-blend": 0.35, "atmosphere-blend": 0.6 },
  };
}

let lookObserver = null;
function lookWatch(box) {
  if (lookObserver) return;
  lookObserver = new ResizeObserver(() => {
    if (lookName() === "classic" || !box.clientWidth || !box.clientHeight) return;
    if (!LOOK.map) { lookPlace(); return; }
    try {
      LOOK.map.resize();
      const c = LOOK.map.getCenter();
      if (!Number.isFinite(c.lng) || !Number.isFinite(LOOK.map.getZoom())) throw new Error("bad camera");
      if (LOOK.track && LOOK.map._irlReady && LOOK.map._irlFramed !== LOOK.track.id) lookTrack(LOOK.track, true);
    } catch (e) {               // (a broken transform cannot be repaired: make the map again)
      LOOK.map.remove(); LOOK.map = null; lookPlace();
    }
  });
  lookObserver.observe(box);
}

function lookPlace() {
  const look = lookName();
  const box = $("lookMap");
  if (look === "classic") {
    $("lookBg").hidden = true;
    if (LOOK.map) { LOOK.map.remove(); LOOK.map = null; }
    document.body.appendChild(box);
    $("teleCharts").hidden = true;
    return;
  }
  if (!LOOK.track && state.selected) LOOK.track = state.tracks.find((x) => x.id === state.selected) || null;
  const host = look === "telemetry" ? $("heroMapSlot") : $("lookBg");
  if (box.parentElement !== host) host.appendChild(box);
  $("lookBg").hidden = look !== "glass";
  if (LOOK.map && LOOK.map._irlLook !== look) { LOOK.map.remove(); LOOK.map = null; }
  lookWatch(box);
  // A map made (or framed) while its box has no size (the look was switched on the Settings page) breaks for good:
  // MapLibre's matrices become NaN ("failed to invert matrix") and it stays black. Wait until the box is shown.
  if (!box.clientWidth || !box.clientHeight) return;
  if (!LOOK.map) {
    LOOK.map = new maplibregl.Map({ container: box, style: lookStyle(look), center: [8.23, 46.8], zoom: 7.6, pitch: 55, maxPitch: 80,
      attributionControl: { compact: true }, fadeDuration: 150 });
    LOOK.map._irlLook = look;
    LOOK.map.on("load", () => { LOOK.map._irlReady = true; if (LOOK.track) lookTrack(LOOK.track, true); });
  } else {
    LOOK.map.resize();
    if (LOOK.track) lookTrack(LOOK.track, true);
  }
}

const lineLen = (pts) => { const c = [0]; for (let i = 1; i < pts.length; i++) c.push(c[i - 1] + dist(pts[i - 1], pts[i])); return c; };

async function lookTrack(t, force) {
  if (!t) return;
  const changed = !LOOK.track || LOOK.track.id !== t.id;
  LOOK.track = t;
  lookStats(t);
  if (lookName() === "classic") return;
  const token = ++LOOK.token;
  const meta = LOOK.meta[t.id] || (LOOK.meta[t.id] = await api(`/api/tracks/${t.id}/meta`).catch(() => ({})));
  if (token !== LOOK.token) return;
  if (t.mode === "route" && LOOK.profile[t.id] === undefined)
    LOOK.profile[t.id] = await api(`/api/tracks/${t.id}/profile`).catch(() => null);
  if (token !== LOOK.token || LOOK.track !== t) return;
  lookStats(t);
  lookCharts(t);
  const m = LOOK.map;
  if (!m || !m._irlReady || LOOK.track !== t) return;
  if (!m.getContainer().clientWidth || !m.getContainer().clientHeight) return;   // (framed again once shown)
  const route = meta.route?.length > 1 ? meta.route : null;
  LOOK.cum = route ? lineLen(route) : null;
  const feats = [];
  if (route) feats.push({ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: route.map(([la, lo]) => [lo, la]) } });
  if (!route && meta.bounds?.length) feats.push({ type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [[...meta.bounds, meta.bounds[0]]] } });
  m.getSource("route").setData({ type: "FeatureCollection", features: feats });
  m.getSource("ends").setData(route ? { type: "FeatureCollection", features: [
    { type: "Feature", properties: { k: "start" }, geometry: { type: "Point", coordinates: [route[0][1], route[0][0]] } },
    { type: "Feature", properties: { k: "finish" }, geometry: { type: "Point", coordinates: [route.at(-1)[1], route.at(-1)[0]] } }] } : emptyFC());
  m.getSource("cursor").setData(emptyFC());
  lookCourse(m, t);
  if (!changed && !force) return;
  // frame the road (or area) and look at it from the side, then frame it on screen
  const b = new maplibregl.LngLatBounds();
  if (route) route.forEach(([la, lo]) => b.extend([lo, la]));
  else if (meta.bounds?.length) meta.bounds.forEach((p) => b.extend(p));
  else if (meta.lat) b.extend([meta.lon, meta.lat]);
  if (b.isEmpty()) return;
  const glass = lookName() === "glass";
  const w = m.getContainer().clientWidth, h = m.getContainer().clientHeight;
  const pad = glass ? { top: Math.min(120, h * 0.14), bottom: Math.min(140, h * 0.18), left: Math.min(300, w * 0.24), right: Math.min(390, w * 0.3) }
    : { top: 40, bottom: 40, left: 40, right: 40 };
  const brg = route ? (bearing(route[0], route.at(-1)) + 90 + 360) % 360 - 180 : -20;
  const cam = m.cameraForBounds(b, { padding: pad, bearing: brg }) || { center: b.getCenter(), zoom: 13 };
  // no camera flight: the map opens straight on the road (user feedback: no animation when the launcher starts)
  const pts = route ? route.map(([la, lo]) => [lo, la]) : [[b.getWest(), b.getSouth()], [b.getEast(), b.getSouth()], [b.getEast(), b.getNorth()], [b.getWest(), b.getNorth()]];
  m.flyTo({ center: cam.center, zoom: Math.min(16, (cam.zoom || 13) + 0.25), bearing: brg, pitch: 62, duration: 0, essential: true, freezeElevation: true });
  m._irlFramed = t.id;
  lookSettled(m, () => lookFit(m, t, pts, pad, 2));
}

/* freezeElevation: MapLibre 4.7 otherwise keeps the centre height it guessed when the flight started (before
   the terrain there was loaded) and the road ends up at the bottom edge. Then the road is framed on screen:
   zoom and pan until its projected outline fills the free part of the window. */
/* Run fn once the terrain under the new view is loaded (screen positions are only right then), 1.5 s at most. */
function lookSettled(m, fn) {
  let done = false;
  const go = () => { if (!done) { done = true; fn(); } };
  m.once("idle", go); setTimeout(go, 1500);
}

function lookFit(m, t, pts, pad, passes) {
  if (!passes || LOOK.track?.id !== t.id || LOOK.map !== m) return;
  const W = m.getContainer().clientWidth, H = m.getContainer().clientHeight;
  if (!W || !H) return;
  let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
  const step = Math.max(1, Math.floor(pts.length / 200));
  for (let i = 0; i < pts.length; i += step) {
    const q = m.project(pts[i]);
    x0 = Math.min(x0, q.x); x1 = Math.max(x1, q.x); y0 = Math.min(y0, q.y); y1 = Math.max(y1, q.y);
  }
  const fx0 = pad.left, fx1 = W - pad.right, fy0 = pad.top, fy1 = H - pad.bottom;
  const k = Math.min((fx1 - fx0) / Math.max(40, x1 - x0), (fy1 - fy0) / Math.max(40, y1 - y0));
  const zoom = Math.max(10, Math.min(16.5, m.getZoom() + Math.log2(k) * 0.85));
  const dx = (x0 + x1) / 2 - (fx0 + fx1) / 2, dy = (y0 + y1) / 2 - (fy0 + fy1) / 2;
  const c = m.unproject([W / 2 + dx, H / 2 + dy]);
  if (Math.abs(dx) < 12 && Math.abs(dy) < 12 && Math.abs(Math.log2(k)) < 0.12) return;
  m.easeTo({ center: c, zoom, duration: 0, essential: true, freezeElevation: true });
  lookSettled(m, () => lookFit(m, t, pts, pad, passes - 1));
}

/* ---------- Start and finish on the track's map: drag the flags along the road, saved at once
   (POST /api/tracks/<id>/course snaps them to the road). Symbol layer + own dragging, because HTML markers
   float above 3D terrain. Undo and "Whole road" sit in the map corner. */
const FLAG_SVG = {
  start: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 26 34" width="52" height="68"><path d="M3 2v31" stroke="#fff" stroke-width="2.5"/><path d="M4 3h19l-4 6 4 6H4z" fill="#30d158" stroke="#fff" stroke-width="1.2"/></svg>`,
  finish: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 26 34" width="52" height="68"><path d="M3 2v31" stroke="#fff" stroke-width="2.5"/><rect x="4" y="3" width="19" height="12" fill="#fff" stroke="#fff" stroke-width="1.2"/><path d="M4 3h4.75v4H4zM13.5 3h4.75v4H13.5zM8.75 7h4.75v4H8.75zM18.25 7H23v4h-4.75zM4 11h4.75v4H4zM13.5 11h4.75v4H13.5z" fill="#111"/></svg>`,
};
const COURSE = { data: {}, undo: null, drag: null, ctl: null };

function flagImages(m) {
  for (const k of ["start", "finish"]) {
    if (m.hasImage(k)) continue;
    const img = new Image(52, 68);
    img.onload = () => { if (m.getStyle() && !m.hasImage(k)) m.addImage(k, img, { pixelRatio: 2 }); };
    img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(FLAG_SVG[k]);
  }
}

function courseDraw(m, c) {
  if (!m.getSource("flags")) return;
  if (!c) { m.getSource("flags").setData(emptyFC()); m.getSource("part").setData(emptyFC()); return; }
  const pt = (k, p) => ({ type: "Feature", properties: { k }, geometry: { type: "Point", coordinates: [p[1], p[0]] } });
  m.getSource("flags").setData({ type: "FeatureCollection", features: [pt("start", c.start_ll), pt("finish", c.finish_ll)] });
  const i = courseSnap(c, c.start_ll), j = courseSnap(c, c.finish_ll);
  const part = c.route_ll.slice(Math.min(i, j), Math.max(i, j) + 1);
  m.getSource("part").setData(part.length > 1 ? { type: "FeatureCollection", features: [{ type: "Feature", properties: {},
    geometry: { type: "LineString", coordinates: part.map(([la, lo]) => [lo, la]) } }] } : emptyFC());
}

function courseSnap(c, p) {
  let best = 0, bd = Infinity;
  c.route_ll.forEach((q, i) => { const d = dist(p, q); if (d < bd) { bd = d; best = i; } });
  return best;
}

async function courseSave(t, body, msg) {
  try {
    await post(`/api/tracks/${t.id}/course`, body);
    COURSE.data[t.id] = await api(`/api/tracks/${t.id}/course`);
    if (LOOK.map && LOOK.track?.id === t.id) courseDraw(LOOK.map, COURSE.data[t.id]);
    courseCtl(t);
    if (msg) toast(msg);
  } catch (e) { toast(e.message, 4500); }
}

function courseCtl(t) {
  let box = COURSE.ctl;
  if (!box) {
    box = COURSE.ctl = el("div", "course-ctl");
    box.append(el("span", "course-hint", "Drag the flags to move start and finish"));
    const undo = el("button", "course-btn", "Undo"); undo.id = "courseUndo";
    const whole = el("button", "course-btn", "Whole road"); whole.id = "courseWhole";
    undo.onclick = () => { const u = COURSE.undo; COURSE.undo = null; if (u && LOOK.track?.id === u.id) courseSave(LOOK.track, { start: u.start, finish: u.finish }, "Start and finish restored"); };
    whole.onclick = () => { const c = COURSE.data[LOOK.track?.id]; if (!c) return; COURSE.undo = { id: LOOK.track.id, start: c.start_ll, finish: c.finish_ll }; courseSave(LOOK.track, { reset: true }, "Start and finish: the whole road"); };
    box.append(undo, whole);
  }
  if (box.parentElement !== $("lookMap")) $("lookMap").appendChild(box);
  const c = t && COURSE.data[t.id];
  box.hidden = !c;
  box.querySelector("#courseUndo").hidden = !(COURSE.undo && COURSE.undo.id === t?.id);
}

async function lookCourse(m, t) {
  flagImages(m);
  if (t.mode !== "route") { courseDraw(m, null); courseCtl(null); return; }
  if (COURSE.data[t.id] === undefined) COURSE.data[t.id] = await api(`/api/tracks/${t.id}/course`).catch(() => null);
  if (LOOK.track?.id !== t.id || LOOK.map !== m) return;
  courseDraw(m, COURSE.data[t.id]);
  courseCtl(t);
  if (m._irlFlags) return;
  m._irlFlags = true;
  const canvas = m.getCanvasContainer();
  m.on("mousemove", "flags", () => { if (!COURSE.drag) canvas.style.cursor = "grab"; });
  m.on("mouseleave", "flags", () => { if (!COURSE.drag) canvas.style.cursor = ""; });
  m.on("mousedown", "flags", (e) => {
    const t2 = LOOK.track, c = COURSE.data[t2?.id];
    if (!c || !e.features?.length) return;
    e.preventDefault();
    COURSE.drag = { k: e.features[0].properties.k, id: t2.id, before: { id: t2.id, start: c.start_ll, finish: c.finish_ll } };
    canvas.style.cursor = "grabbing";
    m.dragPan.disable();
  });
  m.on("mousemove", (e) => {
    const d = COURSE.drag, c = d && COURSE.data[d.id];
    if (!c) return;
    const i = courseSnap(c, [e.lngLat.lat, e.lngLat.lng]);
    c[`${d.k}_ll`] = c.route_ll[i];
    courseDraw(m, c);
  });
  const end = () => {
    const d = COURSE.drag; if (!d) return;
    COURSE.drag = null; canvas.style.cursor = ""; m.dragPan.enable();
    const c = COURSE.data[d.id];
    if (!c || (c.start_ll === d.before.start && c.finish_ll === d.before.finish)) return;
    if (courseSnap(c, c.start_ll) === courseSnap(c, c.finish_ll)) { c.start_ll = d.before.start; c.finish_ll = d.before.finish; courseDraw(m, c); return; }
    COURSE.undo = d.before;
    courseSave(LOOK.track, { start: c.start_ll, finish: c.finish_ll }, d.k === "start" ? "Start moved. The arch is there at your next drive." : "Finish moved. The arch is there at your next drive.");
  };
  m.on("mouseup", end);
  window.addEventListener("mouseup", end);
}

const fmtInt = (v) => Math.round(v).toLocaleString("de-CH").replace(/[’']/g, " ");

function lookStats(t) {
  const dl = $("lookStats");
  dl.innerHTML = "";
  if (lookName() === "classic" || !t) return;
  const p = LOOK.profile[t.id];
  const items = t.mode === "route"
    ? [["Length", `${fmtKm(t.length_m)} km`]].concat(p ? [["Climb", `+${fmtInt(p.climb_m)} m`], ["Range", `${fmtInt(p.min_m)}–${fmtInt(p.max_m)} m`]] : [])
    : [["Area", `${t.area_km2} km²`], t.lap_m ? ["Lap", `${fmtKm(t.lap_m)} km`] : ["Edge", `${(Math.sqrt(t.area_km2 || 0)).toFixed(1)} km`]];
  for (const [k, v] of items) {
    const d = el("div");
    d.append(el("dt", null, k), el("dd", "num", v));
    dl.append(d);
  }
}

function svgEl(tag, attrs) { const e = document.createElementNS(svgNS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; }

function lookCharts(t) {
  const box = $("teleCharts");
  const p = t && LOOK.profile[t.id];
  box.hidden = !(lookName() === "telemetry" && p && p.s?.length > 4);
  if (box.hidden) return;
  const n = p.s.length, L = p.s.at(-1) || 1, X = (i) => (1000 * p.s[i] / L).toFixed(1);
  // elevation: filled area + line
  const zmin = p.min_m, zmax = Math.max(p.max_m, zmin + 10), Y = (z) => (190 - 175 * (z - zmin) / (zmax - zmin)).toFixed(1);
  let d = "";
  for (let i = 0; i < n; i++) d += (i ? " L" : "M") + X(i) + "," + Y(p.z[i]);
  const e = $("teleElev"); e.innerHTML = "";
  const defs = svgEl("defs", {}); const g = svgEl("linearGradient", { id: "teleFill", x1: 0, y1: 0, x2: 0, y2: 1 });
  g.append(svgEl("stop", { offset: "0", "stop-color": "#7FB2FF", "stop-opacity": ".32" }), svgEl("stop", { offset: "1", "stop-color": "#7FB2FF", "stop-opacity": "0" }));
  defs.append(g); e.append(defs);
  e.append(svgEl("path", { d: `${d} L1000,200 L0,200 Z`, fill: "url(#teleFill)" }));
  e.append(svgEl("path", { d, pathLength: 1, fill: "none", stroke: "#7FB2FF", "stroke-width": 1.8, "vector-effect": "non-scaling-stroke" }));
  $("teleElevR").textContent = `${fmtInt(p.min_m)}–${fmtInt(p.max_m)} m`;
  // gradient around zero (clipped at +-gmax)
  const gmax = Math.max(6, Math.min(30, Math.ceil(Math.max(...p.grade.map(Math.abs)) / 2) * 2));
  const G = (v) => (60 - 54 * Math.max(-1, Math.min(1, v / gmax))).toFixed(1);
  d = ""; for (let i = 0; i < n; i++) d += (i ? " L" : "M") + X(i) + "," + G(p.grade[i]);
  const gr = $("teleGrad"); gr.innerHTML = "";
  gr.append(svgEl("path", { d: "M0,60 H1000", stroke: "#3A424B", "stroke-width": 1, "vector-effect": "non-scaling-stroke" }));
  gr.append(svgEl("path", { d, pathLength: 1, fill: "none", stroke: "#F0A35E", "stroke-width": 1.5, "vector-effect": "non-scaling-stroke" }));
  $("teleGradR").textContent = `±${gmax} %`;
  // corner sharpness 1/r, scaled to the sharpest corners (radius 15 m and tighter = full height)
  const C = (v) => (78 - 72 * Math.min(1, v / (1 / 15))).toFixed(1);
  d = ""; for (let i = 0; i < n; i++) d += (i ? " L" : "M") + X(i) + "," + C(p.curv[i]);
  const cv = $("teleCurv"); cv.innerHTML = "";
  cv.append(svgEl("path", { d, pathLength: 1, fill: "none", stroke: "#C9D0D8", "stroke-width": 1.4, "vector-effect": "non-scaling-stroke" }));
  // hover: a line across the charts and a dot on the map at the same place of the road
  for (const s of [e, gr, cv]) {
    const cur = svgEl("path", { d: "M-10,0 V400", stroke: "#F0A35E", "stroke-width": 1, "vector-effect": "non-scaling-stroke", class: "tele-cur" });
    s.append(cur);
    s.onmousemove = (ev) => lookCursor(Math.max(0, Math.min(1, (ev.clientX - s.getBoundingClientRect().left) / s.getBoundingClientRect().width)));
    s.onmouseleave = () => lookCursor(null);
  }
}

function lookCursor(f) {
  document.querySelectorAll(".tele-cur").forEach((c) => c.setAttribute("d", f == null ? "M-10,0 V400" : `M${(f * 1000).toFixed(1)},0 V400`));
  const m = LOOK.map, meta = LOOK.track && LOOK.meta[LOOK.track.id];
  if (!m || !m.getSource("cursor")) return;
  const route = meta?.route;
  if (f == null || !route || !LOOK.cum) { m.getSource("cursor").setData(emptyFC()); return; }
  const s = f * LOOK.cum.at(-1);
  let i = 1; while (i < LOOK.cum.length - 1 && LOOK.cum[i] < s) i++;
  const k = (s - LOOK.cum[i - 1]) / Math.max(1e-6, LOOK.cum[i] - LOOK.cum[i - 1]);
  const la = route[i - 1][0] + k * (route[i][0] - route[i - 1][0]), lo = route[i - 1][1] + k * (route[i][1] - route[i - 1][1]);
  m.getSource("cursor").setData({ type: "FeatureCollection", features: [{ type: "Feature", properties: {}, geometry: { type: "Point", coordinates: [lo, la] } }] });
}

document.addEventListener("irlmap:look", () => { lookPlace(); lookStats(LOOK.track); lookCharts(LOOK.track); });
document.addEventListener("irlmap:track", (e) => lookTrack(e.detail));
document.addEventListener("irlmap:view", (e) => { if (LOOK.map && e.detail === "library") requestAnimationFrame(() => LOOK.map && LOOK.map.resize()); });
window.addEventListener("resize", () => LOOK.map && LOOK.map.resize());
if (lookName() !== "classic") lookPlace();

/* ---------- Drive intro: while Assetto Corsa loads, a car drives the road on the satellite 3D map and the
   camera follows it from behind. Ends at the end of the road, when AC takes the focus (the launcher window
   loses it), after 90 s, or with a click / Esc. 30 frames a second, one map, removed afterwards. */
const CHASE = { map: null, raf: 0, stop: null };
const CHASE_V = 33;              // m/s (about 120 km/h)
const CHASE_CAR = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 64" width="34" height="54"><defs><linearGradient id="cb" x1="0" x2="1"><stop offset="0" stop-color="#c8102e"/><stop offset=".5" stop-color="#ff3b4a"/><stop offset="1" stop-color="#c8102e"/></linearGradient></defs>
<rect x="4" y="2" width="32" height="60" rx="11" fill="url(#cb)" stroke="#5a0610" stroke-width="1.5"/>
<path d="M9 18 Q20 12 31 18 L29 27 Q20 24 11 27Z" fill="#1a2430"/><path d="M11 46 Q20 49 29 46 L30 53 Q20 56 10 53Z" fill="#1a2430"/>
<rect x="8" y="3.5" width="6" height="3" rx="1.5" fill="#fff8d0"/><rect x="26" y="3.5" width="6" height="3" rx="1.5" fill="#fff8d0"/>
<rect x="8" y="58" width="6" height="2.5" rx="1" fill="#ff2030"/><rect x="26" y="58" width="6" height="2.5" rx="1" fill="#ff2030"/></svg>`;

/* The car of the Drive intro and of the 3D preview's fly-along (one component for both). */
/* A symbol layer, not an HTML marker: markers ignore the 3D terrain in MapLibre 4.7 and float off the road. */
function chaseCar(map) {
  const id = "irl-car";
  const car = { pos: map.getCenter().toArray(), rot: 0, ready: false };
  const data = () => ({ type: "FeatureCollection", features: [{ type: "Feature", properties: { r: car.rot }, geometry: { type: "Point", coordinates: car.pos } }] });
  const add = () => {
    if (car.ready || !map.getStyle()) return;
    const img = new Image(68, 108);
    img.onload = () => {
      if (!map.getStyle()) return;
      if (!map.hasImage(id)) map.addImage(id, img, { pixelRatio: 2 });
      if (!map.getSource(id)) map.addSource(id, { type: "geojson", data: data() });
      if (!map.getLayer(id)) map.addLayer({ id, type: "symbol", source: id, layout: { "icon-image": id, "icon-rotate": ["get", "r"],
        "icon-rotation-alignment": "map", "icon-pitch-alignment": "map", "icon-allow-overlap": true, "icon-ignore-placement": true } });
      car.ready = true;
    };
    img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(CHASE_CAR.replace('width="34" height="54"', 'width="68" height="108"'));
  };
  try { map.getStyle() && map.isStyleLoaded() ? add() : map.once("load", add); } catch { map.once("load", add); }
  map.once("idle", add);
  car.setLngLat = (p) => { car.pos = [p[0], p[1]]; if (car.ready) map.getSource(id)?.setData(data()); return car; };
  car.setRotation = (r) => { car.rot = r; if (car.ready) map.getSource(id)?.setData(data()); return car; };
  return car;
}
window.chaseCar = chaseCar;

async function lookChase(trackId) {
  const look = lookName();
  const t = state.tracks.find((x) => x.id === (trackId || state.selected));
  if (!t || t.mode !== "route" || CHASE.map) return false;
  const meta = LOOK.meta[t.id] || (LOOK.meta[t.id] = await api(`/api/tracks/${t.id}/meta`).catch(() => ({})));
  const route = meta.route?.length > 1 ? meta.route : null;
  if (!route) return false;
  const cum = lineLen(route), total = cum.at(-1);
  const at = (s) => {
    s = Math.max(0, Math.min(total, s));
    let i = 1; while (i < cum.length - 1 && cum[i] < s) i++;
    const k = (s - cum[i - 1]) / Math.max(1e-6, cum[i] - cum[i - 1]);
    return [route[i - 1][0] + k * (route[i][0] - route[i - 1][0]), route[i - 1][1] + k * (route[i][1] - route[i - 1][1])];
  };
  const box = el("div", "chase"); box.id = "chase";
  const mapEl = el("div", "chase-map");
  const hud = el("div", "chase-hud");
  const title = el("div", "chase-title", t.title);
  const sub = el("div", "chase-sub num", "Starting Assetto Corsa …");
  const skip = el("button", "chase-skip", "Skip");
  hud.append(el("div", null), skip); hud.firstChild.append(title, sub);
  box.append(mapEl, hud);
  document.body.appendChild(box);
  requestAnimationFrame(() => box.classList.add("on"));
  const style = lookStyle(look === "telemetry" ? "telemetry" : "glass");
  style.layers = style.layers.filter((l) => l.id !== "cursor" && l.id !== "ends");
  const m = new maplibregl.Map({ container: mapEl, style, center: [route[0][1], route[0][0]], zoom: 16.4, pitch: 64,
    bearing: bearing(route[0], at(40)), interactive: false, attributionControl: { compact: true }, fadeDuration: 0 });
  CHASE.map = m;
  const car = chaseCar(m).setLngLat([route[0][1], route[0][0]]);
  m.on("load", () => m.getSource("route").setData({ type: "FeatureCollection", features: [
    { type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: route.map(([la, lo]) => [lo, la]) } }] }));
  let s = 0, head = bearing(route[0], at(40)), camHead = head, last = 0, startT = 0;
  const t0 = performance.now();
  const done = () => {
    if (!CHASE.map) return;
    cancelAnimationFrame(CHASE.raf);
    window.removeEventListener("keydown", onKey); window.removeEventListener("blur", onBlur);
    box.classList.remove("on");
    setTimeout(() => { m.remove(); box.remove(); }, 450);
    CHASE.map = null;
  };
  const onKey = (e) => { if (e.key === "Escape") done(); };
  const onBlur = () => { setTimeout(() => { if (!document.hasFocus()) done(); }, 1500); };   // AC took the screen
  window.addEventListener("keydown", onKey); window.addEventListener("blur", onBlur);
  skip.onclick = done; mapEl.onclick = done;
  CHASE.stop = done;
  const angle = (a) => ((a + 540) % 360) - 180;
  const frame = (now) => {
    if (!CHASE.map) return;
    CHASE.raf = requestAnimationFrame(frame);
    if (!startT && !m.loaded() && now - t0 < 3000) return;   // wait for the first tiles (3 s at most)
    if (!startT) { startT = now; last = now; }
    if (now - last < 33) return;                            // 30 fps is plenty and keeps the GPU calm
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    s += CHASE_V * dt;
    const p = at(s), want = bearing(p, at(s + 25));
    head += angle(want - head) * Math.min(1, dt * 6);
    camHead += angle(head - camHead) * Math.min(1, dt * 1.8);   // the camera swings in a bit later
    car.setLngLat([p[1], p[0]]).setRotation(head);
    m.jumpTo({ center: [p[1], p[0]], bearing: camHead, pitch: 64, zoom: 17.2, padding: { top: m.getContainer().clientHeight * 0.38 } });
    sub.textContent = `Starting Assetto Corsa …   ${(s / 1000).toFixed(1)} / ${(total / 1000).toFixed(1)} km`;
    if (s >= total || now - startT > 90000) done();
  };
  CHASE.raf = requestAnimationFrame(frame);
  return true;
}
window.lookChase = lookChase;
document.addEventListener("irlmap:drive", (e) => lookChase(e.detail));

// Glass detail panel: compact layout when its content is a bit too tall, fade + smooth scrolling when it must scroll
(function fitDetail() {
  const body = document.querySelector(".detail-body");
  if (!body) return;
  const flags = () => {
    const over = body.scrollHeight - body.clientHeight;
    body.classList.toggle("scrolls", over > 1);
    body.classList.toggle("at-end", over <= 1 || body.scrollTop >= over - 2);
  };
  let busy = false;
  const fit = () => {          // (re-decides tight: only on content, look or window changes, never from its own resize)
    if (busy) return;
    busy = true;
    if (document.documentElement.dataset.look !== "glass") body.classList.remove("tight", "scrolls", "at-end");
    else {
      body.classList.remove("tight");
      if (body.scrollHeight > body.clientHeight + 1) body.classList.add("tight");
      flags();
    }
    requestAnimationFrame(() => { busy = false; });
  };
  new MutationObserver(() => requestAnimationFrame(fit)).observe(body, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ["hidden"] });
  new MutationObserver(fit).observe(document.documentElement, { attributes: true, attributeFilter: ["data-look"] });
  body.addEventListener("scroll", flags);
  window.addEventListener("resize", fit);
  fit();
})();
