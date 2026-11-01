// Step 4 (31 Oct): the scorer on the S10, over USB. The test copy of the app
// (com.almuqri.app.scorertest) runs amk_v18_int8 natively (MuqriNative.logProbs)
// and scorer.js in its WebView; this drives it through the WebView's DevTools
// socket and sets every answer beside the laptop's.
//   node phone_run.js
const fs = require("fs");
const path = require("path");
const { execSync } = require("child_process");
const ADB = "C:/Users/msicu/AppData/Local/Android/Sdk/platform-tools/adb.exe -s RF8MA2H994D";   // the S10 only
const APP = "com.almuqri.app.scorertest";
const SCORER = "C:/Users/msicu/Quran_Teacher_v2/mobile/www/scorer.js";
const here = __dirname;
const f32 = name => { const b = fs.readFileSync(path.join(here, name)); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };

require(SCORER);
const S = globalThis.MuqriScorer;
const parity = JSON.parse(fs.readFileSync(path.join(here, "parity.json"), "utf8"));
const clips = JSON.parse(fs.readFileSync(path.join(here, "phone_clips.json"), "utf8"));
const weights = fs.readFileSync(path.join(here, "letter_weights.json"), "utf8");
const verses = fs.readFileSync(path.join(here, "verse_sounds.json"), "utf8");
const waves = f32("phone_waves.bin"), rawLaptop = f32("phone_raw_laptop.bin"), parityLp = f32("parity_lp.bin");
S.setVocab(parity.symbols); S.setNorms(parity.norms);
S.setWeights(JSON.parse(weights)); S.setVerses(JSON.parse(verses));

// Where each parity clip's log-probs start.
const pOff = []; { let o = 0; for (const c of parity.clips) { pOff.push(o); o += c.T * c.C; } }

function maxGap(a, b) { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; }
function argmaxSame(a, b, T, C) {
  let same = 0;
  for (let t = 0; t < T; t++) {
    let ka = 0, kb = 0;
    for (let k = 1; k < C; k++) { if (a[t * C + k] > a[t * C + ka]) ka = k; if (b[t * C + k] > b[t * C + kb]) kb = k; }
    same += ka === kb;
  }
  return same / T;
}
const b64 = arr => Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString("base64");
const unb64 = s => { const b = Buffer.from(s, "base64"); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const sh = cmd => execSync(cmd, { encoding: "utf8" }).trim();
const pss = () => { const m = sh(`${ADB} shell dumpsys meminfo ${APP}`).match(/TOTAL(?: PSS)?:?\s+(\d+)/); return m ? +m[1] / 1000 : null; };

(async () => {
  // 1. On the laptop: the renormalise-and-floor step gives what the scorer read.
  let wOff = 0, rOff = 0, floorGap = 0;
  for (const c of clips) {
    c.wave = waves.subarray(wOff, wOff + c.samples); wOff += c.samples;
    c.rawLaptop = rawLaptop.subarray(rOff, rOff + c.frames * c.classes); rOff += c.frames * c.classes;
    c.lpLaptop = parityLp.subarray(pOff[c.i], pOff[c.i] + c.frames * c.classes);
    floorGap = Math.max(floorGap, maxGap(S.fromModel(c.rawLaptop, c.frames, c.classes), c.lpLaptop));
    c.laptop = S.judgeVerse(c.lpLaptop, c.frames, c.classes, c.verse[0], c.verse[1], "normal", { temperature: 1 });
  }
  console.log(`laptop: fromModel(raw) vs what the scorer read: largest gap ${floorGap.toExponential(2)}`);

  // 2. The phone.
  sh(`${ADB} shell am force-stop ${APP}`);
  sh(`${ADB} shell monkey -p ${APP} -c android.intent.category.LAUNCHER 1`);
  await new Promise(r => setTimeout(r, 6000));
  const pid = sh(`${ADB} shell pidof ${APP}`);
  sh(`${ADB} forward tcp:9223 localabstract:webview_devtools_remote_${pid}`);
  const pages = await (await fetch("http://127.0.0.1:9223/json")).json();
  const page = pages.find(p => p.type === "page");
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  ws.onclose = e => { console.error(`FAILED: the WebView link closed (${e.code}) -- phone unplugged or app stopped?`); process.exit(1); };
  let id = 0; const pending = new Map();
  ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } };
  const send = (method, params) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const run = async (expr, what = "a step") => {
    const r = await Promise.race([send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true }),
      new Promise((_, rej) => setTimeout(() => rej(new Error(`no answer in 5 min: ${what}`)), 300000))]);
    if (r.error) throw new Error(JSON.stringify(r.error));
    if (r.result.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails).slice(0, 600));
    return r.result.result.value;
  };
  const memBefore = pss();
  console.log(`phone: ${await run("navigator.userAgent.match(/Android [\\d.]+; [^)]+/)[0] + ' | ' + location.href")}`);
  await run(fs.readFileSync(SCORER, "utf8"), "loading scorer.js");
  console.log("scorer.js loaded");
  await run(`MuqriScorer.setVocab(${JSON.stringify(parity.symbols)}); MuqriScorer.setNorms(${JSON.stringify(parity.norms)});
             MuqriScorer.setWeights(${weights}); MuqriScorer.setVerses(${verses}); "ok"`, "loading weights and verses");
  console.log("weights and verses loaded");
  await run(`window.__b64 = s => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new Float32Array(u.buffer); };
             window.__judge = (raw, T, C, v) => { const t = performance.now(); const lp = MuqriScorer.fromModel(raw, T, C);
               const j = MuqriScorer.judgeVerse(lp, T, C, v[0], v[1], "normal", { temperature: 1 });
               return { flagged: j.flagged, scores: j.scores, scoreMs: performance.now() - t }; }; "ok"`);

  const rows = [];
  for (const c of clips) {
    // a) The whole clip in one pass (as the laptop scored it).
    const a = await run(`(async () => { const t0 = performance.now();
      const o = await Capacitor.Plugins.MuqriNative.logProbs({ audio: "${b64(c.wave)}" });
      const wall = performance.now() - t0, raw = __b64(o.lp), j = __judge(raw, o.frames, o.classes, ${JSON.stringify(c.verse)});
      return { lp: o.lp, frames: o.frames, classes: o.classes, ms: o.ms, loadMs: o.loadMs, wall, ...j }; })()`);
    // b) 4-second windows, two at a time (the app's pool), pieces joined.
    const wins = [];
    for (let s = 0; s < c.samples; s += 64000) wins.push(c.wave.subarray(s, Math.min(s + 64000, c.samples)));
    if (wins.length > 1 && wins[wins.length - 1].length < 1600) { const last = wins.pop(), prev = wins.pop(); const m = new Float32Array(prev.length + last.length); m.set(prev); m.set(last, prev.length); wins.push(m); }
    const b = await run(`(async () => { const t0 = performance.now();
      const outs = await Promise.all(${JSON.stringify(wins.map(b64))}.map(s => Capacitor.Plugins.MuqriNative.logProbs({ audio: s })));
      const wall = performance.now() - t0, C = outs[0].classes, T = outs.reduce((n, o) => n + o.frames, 0);
      const raw = new Float32Array(T * C); let at = 0; for (const o of outs) { raw.set(__b64(o.lp), at); at += o.frames * C; }
      return { wall, frames: T, ...__judge(raw, T, C, ${JSON.stringify(c.verse)}) }; })()`);
    const raw = unb64(a.lp);
    const same = (x, y) => x.reduce((n, f, k) => n + (f !== y[k]), 0);
    const row = {
      sec: c.samples / 16000, frames: a.frames, framesOk: a.frames === c.frames,
      rawGap: maxGap(raw, c.rawLaptop), argmax: argmaxSame(raw, c.rawLaptop, c.frames, c.classes),
      scoreGap: Math.max(...a.scores.map((s, k) => Math.abs(s - c.laptop.scores[k]))),
      marksDiffer: same(a.flagged, c.laptop.flagged), marks: a.flagged.filter(Boolean).length,
      laptopMarks: c.laptop.flagged.filter(Boolean).length, winMarksDiffer: same(b.flagged, c.laptop.flagged),
      modelMs: a.ms, wallMs: a.wall, scoreMs: a.scoreMs, winWallMs: b.wall, loadMs: a.loadMs,
    };
    rows.push(row);
    console.log(`${row.sec.toFixed(1).padStart(5)} s | model ${String(row.modelMs).padStart(5)} ms, round trip ${row.wallMs.toFixed(0).padStart(5)} ms, ` +
      `windows ${row.winWallMs.toFixed(0).padStart(5)} ms, scorer ${row.scoreMs.toFixed(0).padStart(3)} ms | raw gap ${row.rawGap.toExponential(1)}, ` +
      `same best sound ${(100 * row.argmax).toFixed(1)}% | marks ${row.marks} (laptop ${row.laptopMarks}), differ ${row.marksDiffer}, windows differ ${row.winMarksDiffer}`);
  }
  const memAfter = pss();
  fs.writeFileSync(path.join(here, "phone_results.json"), JSON.stringify({ rows, memBefore, memAfter }, null, 1));
  const tot = k => rows.reduce((n, r) => n + r[k], 0);
  console.log(`\nmodel load ${rows[0].loadMs} ms; memory (PSS) ${memBefore} MB before, ${memAfter} MB after`);
  console.log(`audio ${tot("sec").toFixed(0)} s: model ${(tot("modelMs") / 1000).toFixed(1)} s whole-clip, ` +
    `${(tot("winWallMs") / 1000).toFixed(1)} s in windows; scorer ${tot("scoreMs").toFixed(0)} ms in all`);
  console.log(`marks that differ from the laptop: ${tot("marksDiffer")} (whole clip), ${tot("winMarksDiffer")} (windows), of ${rows.reduce((n, r) => n + r.frames && 0, 0) || "all"} sounds judged`);
  ws.close();
  sh(`${ADB} forward --remove tcp:9223`);
})().catch(e => { console.error("FAILED:", e.message); process.exit(1); });
