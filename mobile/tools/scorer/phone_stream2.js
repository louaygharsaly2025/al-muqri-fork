// Live mode on the S10 IN REAL TIME: each exam clip is played out as the
// app's recorder would hear it (index.html start(): 85 ms blocks, a partial
// at each word gap once 1.6 s of new audio has come, a final after a 0.5 s
// pause, a forced cut at 13 s), each event sent to /chunk at the moment it
// would happen. A partial is dropped while a request is in flight, as send()
// does; a final always goes. Measures the wait from the last final (the
// verse's end) to the verse's verdict, and its marks against the laptop's.
//   node phone_stream.js
const fs = require("fs"), path = require("path"), { execSync } = require("child_process");
const ADB = "C:/Users/msicu/AppData/Local/Android/Sdk/platform-tools/adb.exe -s R5CR20HZTCW", APP = "com.almuqri.app.scorertest";
const here = __dirname, sh = c => execSync(c, { encoding: "utf8" }).trim();
const f32 = n => { const b = fs.readFileSync(path.join(here, n)); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
require("C:/Users/msicu/Quran_Teacher_v2/mobile/www/scorer.js");
const S = globalThis.MuqriScorer;
S.setWeights(JSON.parse(fs.readFileSync(path.join(here, "letter_weights.json"), "utf8")));
S.setVerses(JSON.parse(fs.readFileSync(path.join(here, "verse_sounds.json"), "utf8")));
const parity = JSON.parse(fs.readFileSync(path.join(here, "parity.json"), "utf8"));
const clips = JSON.parse(fs.readFileSync(path.join(here, "phone_clips.json"), "utf8"));
const waves = f32("phone_waves.bin"), parityLp = f32("parity_lp.bin");
const pOff = []; { let o = 0; for (const c of parity.clips) { pOff.push(o); o += c.T * c.C; } }
const b64 = a => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString("base64");
const sleep = ms => new Promise(r => setTimeout(r, Math.max(0, ms)));
const pages = JSON.parse(fs.readFileSync("C:/Users/msicu/Quran_Teacher_v2/mobile/www/quran_data.json", "utf8")).pages;
const pageOf = (s, a) => Object.keys(pages).find(k => { const [ps, f, t] = k.split(":").map(Number); return ps === s && f <= a && a <= t; });

function laptopWords(c) {
  const lp = parityLp.subarray(pOff[c.i], pOff[c.i] + c.frames * c.classes);
  const j = S.judgeVerse(lp, c.frames, c.classes, c.verse[0], c.verse[1], "normal", { temperature: 1 });
  const st = S.verse(c.verse[0], c.verse[1]).starts;
  return st.map((a, w) => j.flagged.slice(a, w + 1 < st.length ? st[w + 1] : j.flagged.length).some(Boolean));
}
// The recorder's events: {kind, audio (phrase so far), t (seconds into the clip), seq}.
function liveCuts(a) {
  const SR = 16000, BLOCK = 1365, ms = BLOCK / SR * 1000, ev = [];
  let phrase = [], pre = [], speaking = false, silent = 0, sent = 0, seq = 1;
  const len = x => x.reduce((n, b) => n + b.length, 0), cat = x => { const o = new Float32Array(len(x)); let k = 0; for (const b of x) { o.set(b, k); k += b.length; } return o; };
  const flush = t => { if (len(phrase) >= SR * 0.4) ev.push({ kind: "final", audio: cat(phrase), t, seq }); seq++; phrase = []; pre = []; speaking = false; silent = 0; sent = 0; };
  for (let s = 0; s < a.length; s += BLOCK) {
    const d = a.subarray(s, Math.min(s + BLOCK, a.length)), t = Math.min(s + BLOCK, a.length) / SR;
    let e = 0; for (const v of d) e += v * v; const rms = Math.sqrt(e / d.length);
    if (rms >= 0.006) { if (!speaking) { speaking = true; phrase = pre.slice(); pre = []; } silent = 0; phrase.push(d); }
    else if (speaking) { silent += ms; phrase.push(d); if (silent >= 500) { flush(t); continue; } }
    else { pre.push(d); while (len(pre) > SR * 0.25 && pre.length > 1) pre.shift(); }
    if (speaking) {
      const tot = len(phrase), grown = tot - sent;
      if (grown >= SR * 0.25 && ((silent > 0 && silent < 500) || grown >= SR * 2)) { sent = tot; ev.push({ kind: "partial", audio: cat(phrase), t, seq }); }
      if (tot > SR * 13) flush(t);
    }
  }
  if (phrase.length) flush(a.length / SR);
  return ev;
}

(async () => {
  sh(`${ADB} shell am force-stop ${APP}`); sh(`${ADB} shell monkey -p ${APP} -c android.intent.category.LAUNCHER 1`);
  await sleep(8000);
  sh(`${ADB} forward tcp:9223 localabstract:webview_devtools_remote_${sh(`${ADB} shell pidof ${APP}`)}`);
  const page = (await (await fetch("http://127.0.0.1:9223/json")).json()).find(p => p.type === "page");
  const ws = new WebSocket(page.webSocketDebuggerUrl); await new Promise(r => ws.onopen = r);
  let id = 0; const pend = new Map();
  ws.onmessage = e => { const m = JSON.parse(e.data); if (pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
  const run = async expr => {
    const r = await new Promise(res => { const i = ++id; pend.set(i, res); ws.send(JSON.stringify({ id: i, method: "Runtime.evaluate", params: { expression: expr, awaitPromise: true, returnByValue: true } })); });
    if (r.result.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails).slice(0, 500));
    return r.result.result.value;
  };
  console.log("models on the phone:", JSON.stringify(await run(`(async()=>{ try{ await window.muqriEngineReady(); }catch(e){} await window.scorerAvailable(); return window.MUQRI_MODELS; })()`)));
  await run(`window.__page = async key => { const [sura, s, e] = key.split(':').map(Number);
      const r = await fetch('/page', { method: 'POST', body: JSON.stringify({ sura, start_aya: s, end_aya: e }) }).then(r => r.json()); return !!r.ok; };
    window.__chunk = async (b, seq, partial, stop) => {
      const u = atob(b), x = new Uint8Array(u.length); for (let i = 0; i < u.length; i++) x[i] = u.charCodeAt(i);
      const fd = new FormData(); fd.append('audio', encodeWav(new Float32Array(x.buffer), 16000), 'c.wav'); fd.append('seq', String(seq));
      if (partial) fd.append('partial', '1'); if (stop) fd.append('stop', '1');
      const r = await fetch('/chunk', { method: 'POST', body: fd }).then(r => r.json());
      return { state: r.state || {}, error: r.error || null, at: Date.now() };
    }; "ok"`);

  let off = 0, judged = 0, same = 0, all = 0, n = 0, tinted = 0;
  const waits = [];
  const pick = clips.filter(c => c.samples / 16000 >= 3 && c.samples / 16000 <= 25);
  for (const c of clips) {
    const w = waves.subarray(off, off + c.samples); off += c.samples;
    if (!pick.includes(c)) continue;
    n++;
    const ev = liveCuts(w), nWords = S.verse(c.verse[0], c.verse[1]).starts.length;
    await run(`fetch('/reset').then(() => __page("${pageOf(c.verse[0], c.verse[1])}"))`);
    const t0 = Date.now(); let busy = false, sawTint = false, sentP = 0, verdictAt = null, lastState = {};
    const judgedIn = st => { for (let k = 0; k < nWords; k++) { const v = st[`${c.verse[1]}:${k}`]; if (v !== "good" && v !== "bad") return false; } return true; };
    const seen = r => { if (Object.values(r.state).includes("heard")) sawTint = true; if (judgedIn(r.state)) { lastState = r.state; if (verdictAt === null) verdictAt = Date.now(); } return r; };
    const inflight = [];
    const lastFinalEv = ev.filter(e => e.kind === "final").pop();
    for (const e of ev) {
      await sleep(t0 + e.t * 1000 - Date.now());
      if (e.kind === "partial") {
        // queued, as the app now does
        busy = true; sentP++;
        inflight.push(run(`__chunk("${b64(e.audio)}", ${e.seq}, true)`).then(r => { busy = false; return seen(r); }));
      } else {
        inflight.push(run(`__chunk("${b64(e.audio)}", ${e.seq}, false, ${e === ev[ev.length - 1] ? "true" : "false"})`).then(seen));
      }
    }
    await Promise.all(inflight);
    const r = { state: lastState };
    const spokeEnd = t0 + (lastFinalEv.t - 0.5) * 1000;
    const wait = verdictAt === null ? -1 : verdictAt - spokeEnd;
    const lap = laptopWords(c);
    let here = 0, s = 0;
    for (let k = 0; k < nWords; k++) { const v = r.state[`${c.verse[1]}:${k}`]; if (v === "good" || v === "bad") { here++; s += (v === "bad") === lap[k]; } }
    const ok = here === nWords;
    if (ok) { judged++; same += s; all += nWords; waits.push(wait); }
    tinted += sawTint;
    console.log(`${(c.samples / 16000).toFixed(1).padStart(5)} s ${c.verse.join(":").padEnd(7)} | ${ev.filter(e => e.kind === "partial").length} partials (${sentP} sent), ` +
      `${ev.filter(e => e.kind === "final").length} finals | words tinted while reciting: ${sawTint ? "yes" : "no"} | ` +
      `${ok ? "verse judged" : "NOT judged"} ${wait} ms after the last word | same as laptop ${s}/${nWords}`);
  }
  waits.sort((a, b) => a - b);
  console.log(`\njudged ${judged}/${n}; tinted while reciting ${tinted}/${n}; wait after the last word: median ${waits[waits.length >> 1]} ms, ` +
    `worst ${waits[waits.length - 1]} ms; word verdicts same as the laptop ${same}/${all}`);
  ws.close(); sh(`${ADB} forward --remove tcp:9223`);
})().catch(e => { console.error("FAILED:", e.message); process.exit(1); });
