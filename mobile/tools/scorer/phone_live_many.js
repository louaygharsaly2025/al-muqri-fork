// LIVE MODE on the S10: exam clips sent to /chunk as the Start button sends them,
// own code (WAV -> /scorer, the route a selected whole verse uses), each clip
// in TWO phrases split at its quietest moment near the middle, as a reciter
// pausing would send it. Word marks set beside the laptop's.
//   node phone_e2e.js
const fs = require("fs"), path = require("path"), { execSync } = require("child_process");
const ADB = "C:/Users/msicu/AppData/Local/Android/Sdk/platform-tools/adb.exe -s RF8MA2H994D", APP = "com.almuqri.app.scorertest";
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

// The laptop's word marks for a whole verse: a word is red when any of its sounds is marked.
function laptopWords(c) {
  const lp = parityLp.subarray(pOff[c.i], pOff[c.i] + c.frames * c.classes);
  const j = S.judgeVerse(lp, c.frames, c.classes, c.verse[0], c.verse[1], "normal", { temperature: 1 });
  const st = S.verse(c.verse[0], c.verse[1]).starts;
  return st.map((a, w) => j.flagged.slice(a, w + 1 < st.length ? st[w + 1] : j.flagged.length).some(Boolean));
}
function quietSplit(w) {
  let best = Math.floor(w.length / 2), bestE = Infinity;
  for (let s = Math.floor(w.length * 0.4); s + 320 < w.length * 0.6; s += 160) {
    let e = 0; for (let k = 0; k < 320; k++) e += w[s + k] * w[s + k];
    if (e < bestE) { bestE = e; best = s + 160; }
  }
  return best;
}

(async () => {
  sh(`${ADB} shell am force-stop ${APP}`); sh(`${ADB} shell monkey -p ${APP} -c android.intent.category.LAUNCHER 1`);
  await new Promise(r => setTimeout(r, 8000));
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
  const pages = JSON.parse(fs.readFileSync("C:/Users/msicu/Quran_Teacher_v2/mobile/www/quran_data.json", "utf8")).pages;
  const pageOf = (s, a) => Object.keys(pages).find(k => { const [ps, f, t] = k.split(":").map(Number); return ps === s && f <= a && a <= t; });
  await run(`window.__page = async key => { const [sura, s, e] = key.split(':').map(Number);
      const r = await fetch('/page', { method: 'POST', body: JSON.stringify({ sura, start_aya: s, end_aya: e }) }).then(r => r.json()); return !!r.ok; };
    window.__chunk = async (b, seq) => {
      const u = atob(b), x = new Uint8Array(u.length); for (let i = 0; i < u.length; i++) x[i] = u.charCodeAt(i);
      const fd = new FormData(); fd.append('audio', encodeWav(new Float32Array(x.buffer), 16000), 'c.wav'); fd.append('seq', String(seq));
      const t = performance.now(); const r = await fetch('/chunk', { method: 'POST', body: fd }).then(r => r.json());
      return { ms: performance.now() - t, state: r.state || {}, error: r.error || null };
    }; "ok"`);
  let off = 0, judged = 0, waited = 0, wordsSame = 0, wordsAll = 0, wrongVerse = 0;
  const pick = clips.filter(c => c.samples / 16000 >= 3 && c.samples / 16000 <= 25);
  for (const c of clips) {
    const w = waves.subarray(off, off + c.samples); off += c.samples;
    if (!pick.includes(c)) continue;
    const nWords = S.verse(c.verse[0], c.verse[1]).starts.length, cut = quietSplit(w);
    const key = pageOf(c.verse[0], c.verse[1]);
    await run(`fetch('/reset').then(() => __page("${key}"))`);
    // MANY short phrases, cut at quiet points ~1.3 s apart, as a reciter pausing inside a verse sends them
    const cuts = [0];
    for (let at = 20800; at < c.samples - 12000; ) {
      let best = at, bestE = Infinity;
      for (let p = at; p < Math.min(at + 9600, c.samples - 320); p += 160) { let e = 0; for (let q = 0; q < 320; q++) e += w[p + q] * w[p + q]; if (e < bestE) { bestE = e; best = p + 160; } }
      cuts.push(best); at = best + 20800;
    }
    cuts.push(c.samples);
    let a = null, b = null;
    for (let p = 0; p + 1 < cuts.length; p++) {
      const r = await run(`__chunk("${b64(w.subarray(cuts[p], cuts[p + 1]))}", ${100 * c.i + p})`);
      if (p === 0) a = r; b = r;
      if (Object.keys(r.state).length && p + 2 < cuts.length) { b = r; console.log(`   judged early, after phrase ${p + 1} of ${cuts.length - 1}`); break; }
    }
    console.log(`   ${cuts.length - 1} phrases`);
    const early = Object.keys(a.state).length;
    waited += !early;
    const lap = laptopWords(c);
    let same = 0, here = 0;
    for (let k = 0; k < nWords; k++) { const v = b.state[`${c.verse[1]}:${k}`]; if (v) { here++; same += (v === "bad") === lap[k]; } }
    const others = Object.keys(b.state).filter(k => !k.startsWith(c.verse[1] + ":")).length;
    wrongVerse += others > 0;
    if (here === nWords) { judged++; wordsSame += same; wordsAll += nWords; }
    console.log(`${(c.samples / 16000).toFixed(1).padStart(5)} s ${c.verse.join(":").padEnd(7)} page ${key.padEnd(10)} | phrase 1: ${early ? "painted " + early + " words" : "waits"} (${a.ms.toFixed(0)} ms) | ` +
      `phrase 2: ${here === nWords ? "verse judged" : (b.error ? "ERR " + b.error : "not judged")} in ${b.ms.toFixed(0)} ms` +
      (others ? ` | ${others} words of OTHER verses painted` : "") +
      ` | red ${Object.values(b.state).filter(v => v === "bad").length} (laptop ${lap.filter(Boolean).length}), same ${same}/${nWords}`);
  }
  console.log(`\nwaited after phrase 1: ${waited}/${pick.length}; verse judged after phrase 2: ${judged}/${pick.length}; ` +
    `other verses painted: ${wrongVerse}; word verdicts same as the laptop: ${wordsSame}/${wordsAll}`);
  ws.close(); sh(`${ADB} forward --remove tcp:9223`);
})().catch(e => { console.error("FAILED:", e.message); process.exit(1); });
