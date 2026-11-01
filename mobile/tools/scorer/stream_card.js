// The exam card for the live-mode emulation (stream_emulate.py): each clip's
// raw model output joined from its pieces, judged against its whole verse
// by scorer.js with the shipped files, word marks against the hand marks.
//   node stream_card.js
const fs = require("fs"), path = require("path");
require("C:/Users/msicu/Quran_Teacher_v2/mobile/www/scorer.js");
const S = globalThis.MuqriScorer, here = __dirname;
S.setWeights(JSON.parse(fs.readFileSync(path.join(here, "letter_weights.json"), "utf8")));
S.setVerses(JSON.parse(fs.readFileSync(path.join(here, "verse_sounds.json"), "utf8")));
const marks = JSON.parse(fs.readFileSync(path.join(here, "exam_marks.json"), "utf8"));
const parity = JSON.parse(fs.readFileSync(path.join(here, "parity.json"), "utf8"));
const f32 = n => { const b = fs.readFileSync(path.join(here, n)); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };

function card(rows) {
  let tp = 0, fp = 0, fn = 0, clean = 0, corr = 0;
  for (const { f, h } of rows) {
    for (let k = 0; k < h.length; k++) { if (f[k] && h[k]) tp++; else if (f[k]) fp++; else if (h[k]) fn++; }
    if (!h.some(Boolean)) { corr++; if (!f.some(Boolean)) clean++; }
  }
  const p = tp / (tp + fp || 1), r = tp / (tp + fn || 1);
  return `precision ${(100 * p).toFixed(1)}%  recall ${(100 * r).toFixed(1)}%  F1 ${(p + r ? 2 * p * r / (p + r) : 0).toFixed(3)}  clean passed ${(100 * clean / corr).toFixed(1)}%`;
}
function score(getLp, n, strict) {
  const rows = [];
  for (let i = 0; i < n; i++) {
    const m = marks[i], { lp, T } = getLp(i);
    const j = T ? S.judgeVerse(lp, T, 44, m.verse[0], m.verse[1], strict, { temperature: 1 }) : null;
    rows.push({ f: m.pos.map(p => !!(j && j.flagged[p])), h: m.human });
  }
  return card(rows) + `  (${n} clips)`;
}
const ways = {};
for (const k of ["phrase", "stream"]) {
  const meta = JSON.parse(fs.readFileSync(path.join(here, `stream_${k}.json`), "utf8")), raw = f32(`stream_${k}.bin`);
  const offs = []; let o = 0; for (const T of meta.frames) { offs.push(o); o += T * 44; }
  ways[k] = { n: meta.frames.length, runs: meta.runs.reduce((a, b) => a + b, 0),
    get: i => { const T = meta.frames[i]; return { T, lp: T ? S.fromModel(raw.subarray(offs[i], offs[i] + T * 44), T, 44) : null }; } };
}
const plp = f32("parity_lp.bin"), poffs = []; { let o = 0; for (const c of parity.clips) { poffs.push(o); o += c.T * c.C; } }
const whole = i => ({ T: parity.clips[i].T, lp: plp.subarray(poffs[i], poffs[i] + parity.clips[i].T * 44) });
const n = ways.phrase.n;
for (const strict of ["quieter", "normal"]) {
  console.log(`\nat "${strict}" (the app uses normal):`);
  console.log(`  whole clip, laptop:              ${score(whole, n, strict)}`);
  console.log(`  per phrase (the S10 today):      ${score(ways.phrase.get, n, strict)}`);
  console.log(`  as it comes (while reciting):    ${score(ways.stream.get, n, strict)}`);
}
console.log(`\nmodel runs: per phrase ${ways.phrase.runs}, as it comes ${ways.stream.runs}`);
