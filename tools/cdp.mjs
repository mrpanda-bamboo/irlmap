// Headless UI test driver for the launcher (Chrome DevTools Protocol, no extra packages).
// node tools/cdp.mjs steps.json  — steps: [{nav:url}|{size:[w,h]}|{eval:"js"}|{wait:ms}|{shot:"file.png"}|{until:"js", timeout:ms}]
// Screenshots go to cache/shots/ (or $IRLMAP_SHOTS).
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
const root = join(fileURLToPath(new URL(".", import.meta.url)), "..");
const dir = process.env.IRLMAP_SHOTS || join(root, "cache", "shots");
mkdirSync(dir, { recursive: true });
const steps = JSON.parse(readFileSync(process.argv[2], "utf8"));
const port = 9333;
const chrome = spawn("C:/Program Files/Google/Chrome/Application/chrome.exe", [
  "--headless=new", `--remote-debugging-port=${port}`, "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
  "--hide-scrollbars", `--user-data-dir=${join(dir, "chrome-cdp")}`, "--window-size=1440,900", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let targets;
for (let i = 0; i < 50; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); break; } catch { await sleep(200); } }
const page = targets.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => (ws.onopen = r));
let id = 0; const waiters = {};
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && waiters[d.id]) { waiters[d.id](d); delete waiters[d.id]; } else if (d.method === "Runtime.consoleAPICalled" || d.method === "Runtime.exceptionThrown") console.log("console:", JSON.stringify(d.params.args?.map(a => a.value) || d.params.exceptionDetails?.exception?.description)); };
const send = (method, params = {}) => new Promise((r) => { const i = ++id; waiters[i] = r; ws.send(JSON.stringify({ id: i, method, params })); });
await send("Runtime.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
const evaljs = async (expr) => { const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true }); return r.result?.exceptionDetails ? "ERR " + r.result.exceptionDetails.exception?.description : r.result?.result?.value; };
try {
  for (const s of steps) {
    if (s.nav) { await send("Page.navigate", { url: s.nav }); await sleep(s.wait || 2500); }
    else if (s.eval) { const v = await evaljs(s.eval); if (v !== undefined) console.log("eval:", typeof v === "string" ? v : JSON.stringify(v)); }
    else if (s.size) { await send("Emulation.setDeviceMetricsOverride", { width: s.size[0], height: s.size[1], deviceScaleFactor: 1, mobile: false }); await sleep(400); }
    else if (s.wait) await sleep(s.wait);
    else if (s.until) { const t0 = Date.now(); while (Date.now() - t0 < (s.timeout || 30000)) { if (await evaljs(s.until)) break; await sleep(500); } console.log("until", s.until.slice(0, 50), Date.now() - t0, "ms"); }
    else if (s.shot) { const r = await send("Page.captureScreenshot", { format: "png" }); writeFileSync(join(dir, s.shot), Buffer.from(r.result.data, "base64")); console.log("shot", s.shot); }
  }
} finally { ws.close(); chrome.kill(); }
