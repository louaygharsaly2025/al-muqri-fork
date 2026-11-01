// The Recite path on the S10, end to end: exam clips sent through the app's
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
  await run(`window.__send = async (b, n, sura, aya, words, sig) => {
    const u = atob(b), x = new Uint8Array(u.length); for (let i = 0; i < u.length; i++) x[i] = u.charCodeAt(i);
    const sel = document.getElementById('sura'); sel.value = String(sura);
    const fd = new FormData(); fd.append('audio', encodeWav(new Float32Array(x.buffer), 16000), 's.wav');
    fd.append('spans', JSON.stringify([{ aya, from: 0, to: words - 1 }])); fd.append('sig', sig);
    const t = performance.now(); const r = await fetch('/scorer', { method: 'POST', body: fd }).then(r => r.json());
    return { ms: performance.now() - t, more: !!r.more, ok: !!r.ok, error: r.error || null,
             bad: (r.words || []).map(w => w.status === 'bad'), reasons: (r.words || []).filter(w => w.reason).map(w => w.reason.en) };
  }; "ok"`);

  let off = 0, wordsSame = 0, wordsAll = 0, firstMore = 0, judged = 0;
  const pick = clips.filter(c => c.samples / 16000 >= 3 && c.samples / 16000 <= 25);
  for (const c of clips) {
    const w = waves.subarray(off, off + c.samples); off += c.samples;
    if (!pick.includes(c)) continue;
    const nWords = S.verse(c.verse[0], c.verse[1]).starts.length, cut = quietSplit(w);
    const a = await run(`__send("${b64(w.subarray(0, cut))}", ${cut}, ${c.verse[0]}, ${c.verse[1]}, ${nWords}, "t${c.i}")`);
    const b = await run(`__send("${b64(w.subarray(cut))}", ${c.samples - cut}, ${c.verse[0]}, ${c.verse[1]}, ${nWords}, "t${c.i}")`);
    firstMore += a.more;
    const lap = laptopWords(c);
    let same = 0;
    if (b.ok) { judged++; for (let k = 0; k < nWords; k++) same += (b.bad[k] === lap[k]); wordsSame += same; wordsAll += nWords; }
    console.log(`${(c.samples / 16000).toFixed(1).padStart(5)} s ${c.verse.join(":").padEnd(7)} | phrase 1: ${a.more ? "keep going" : (a.ok ? "judged early!" : "ERR " + a.error)} (${a.ms.toFixed(0)} ms) | ` +
      `phrase 2: ${b.ok ? "judged" : (b.more ? "still keep going" : "ERR " + b.error)} in ${b.ms.toFixed(0)} ms | red words ${b.bad.filter(Boolean).length} (laptop ${lap.filter(Boolean).length}), same verdict ${same}/${nWords}` +
      (b.reasons.length ? ` | e.g. "${b.reasons[0]}"` : ""));
  }
  console.log(`\nfirst phrase said "keep going": ${firstMore}/${pick.length}; judged after the second: ${judged}/${pick.length}; ` +
    `word verdicts same as the laptop: ${wordsSame}/${wordsAll}`);
  ws.close(); sh(`${ADB} forward --remove tcp:9223`);
})().catch(e => { console.error("FAILED:", e.message); process.exit(1); });
