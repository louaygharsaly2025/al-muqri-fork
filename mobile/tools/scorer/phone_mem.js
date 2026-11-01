// Memory on the S10 when the model only ever hears 4-second windows (two at a time).
const fs = require("fs"), path = require("path"), { execSync } = require("child_process");
const ADB = "C:/Users/msicu/AppData/Local/Android/Sdk/platform-tools/adb.exe -s RF8MA2H994D", APP = "com.almuqri.app.scorertest";
const here = __dirname, sh = c => execSync(c, { encoding: "utf8" }).trim();
const pss = () => +sh(`${ADB} shell dumpsys meminfo ${APP}`).match(/TOTAL(?: PSS)?:?\s+(\d+)/)[1] / 1000;
const clips = JSON.parse(fs.readFileSync(path.join(here, "phone_clips.json"), "utf8"));
const b = fs.readFileSync(path.join(here, "phone_waves.bin")); const waves = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
const b64 = a => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString("base64");
(async () => {
  sh(`${ADB} shell am force-stop ${APP}`); sh(`${ADB} shell monkey -p ${APP} -c android.intent.category.LAUNCHER 1`);
  await new Promise(r => setTimeout(r, 6000));
  sh(`${ADB} forward tcp:9223 localabstract:webview_devtools_remote_${sh(`${ADB} shell pidof ${APP}`)}`);
  const page = (await (await fetch("http://127.0.0.1:9223/json")).json()).find(p => p.type === "page");
  const ws = new WebSocket(page.webSocketDebuggerUrl); await new Promise(r => ws.onopen = r);
  let id = 0; const pend = new Map();
  ws.onmessage = e => { const m = JSON.parse(e.data); if (pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
  const run = expr => new Promise(r => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method: "Runtime.evaluate", params: { expression: expr, awaitPromise: true, returnByValue: true } })); });
  const start = pss(); let peak = start, off = 0;
  for (const c of clips) {
    const w = waves.subarray(off, off + c.samples); off += c.samples;
    const wins = []; for (let s = 0; s < c.samples; s += 64000) wins.push(b64(w.subarray(s, Math.min(s + 64000, c.samples))));
    await run(`Promise.all(${JSON.stringify(wins)}.map(s => Capacitor.Plugins.MuqriNative.logProbs({ audio: s }))).then(o => o.length)`);
    peak = Math.max(peak, pss());
  }
  console.log(`windows only: memory (PSS) ${start} MB at start, highest ${peak} MB, ${pss()} MB at the end`);
  ws.onclose = null; ws.close(); sh(`${ADB} forward --remove tcp:9223`);
})();
