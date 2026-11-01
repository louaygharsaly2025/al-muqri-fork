// The cut of sounds outside the verse (scorer.verseSpan), on the 475 exam
// clips: the exam card with and without it, judged against the whole verse
// with the shipped files.
const fs = require("fs"), path = require("path");
require("C:/Users/msicu/Quran_Teacher_v2/mobile/www/scorer.js");
const S = globalThis.MuqriScorer, here = __dirname;
S.setWeights(JSON.parse(fs.readFileSync(path.join(here, "letter_weights.json"), "utf8")));
S.setVerses(JSON.parse(fs.readFileSync(path.join(here, "verse_sounds.json"), "utf8")));
const marks = JSON.parse(fs.readFileSync(path.join(here, "exam_marks.json"), "utf8"));
const parity = JSON.parse(fs.readFileSync(path.join(here, "parity.json"), "utf8"));
const b = fs.readFileSync(path.join(here, "parity_lp.bin")), all = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
function card(rows) {
  let tp = 0, fp = 0, fn = 0, clean = 0, corr = 0;
  for (const { f, h } of rows) {
    for (let k = 0; k < h.length; k++) { if (f[k] && h[k]) tp++; else if (f[k]) fp++; else if (h[k]) fn++; }
    if (!h.some(Boolean)) { corr++; if (!f.some(Boolean)) clean++; }
  }
  const p = tp / (tp + fp || 1), r = tp / (tp + fn || 1);
  return `clean verses passed ${(100 * clean / corr).toFixed(1)}%  mistakes caught ${(100 * r).toFixed(1)}%  marks real ${(100 * p).toFixed(1)}%  F1 ${(2 * p * r / (p + r || 1)).toFixed(3)}`;
}
let off = 0, cut = 0, cutFrames = 0, total = 0;
const rows = { normal: [[], []], quieter: [[], []] };
for (let i = 0; i < parity.clips.length; i++) {
  const c = parity.clips[i], m = marks[i], T = c.T;
  const lp = all.subarray(off, off + T * 44); off += T * 44;
  const v = S.verse(m.verse[0], m.verse[1]);
  const [a, z] = S.verseSpan(lp, T, 44, v.ref);
  const ok = z - a >= 0.6 * T;
  if (ok && (a > 0 || z < T)) { cut++; cutFrames += T - (z - a); }
  total += T;
  for (const st of ["normal", "quieter"]) {
    const j0 = S.judgeVerse(lp, T, 44, m.verse[0], m.verse[1], st, { temperature: 1 });
    const lc = ok ? lp.subarray(a * 44, z * 44) : lp, Tc = ok ? z - a : T;
    const j1 = S.judgeVerse(lc, Tc, 44, m.verse[0], m.verse[1], st, { temperature: 1 });
    rows[st][0].push({ f: m.pos.map(p => !!(j0 && j0.flagged[p])), h: m.human });
    rows[st][1].push({ f: m.pos.map(p => !!(j1 && j1.flagged[p])), h: m.human });
  }
}
console.log(`clips with sounds cut off: ${cut}/${parity.clips.length} (${(100 * cutFrames / total).toFixed(1)}% of all frames)`);
for (const st of ["normal", "quieter"]) {
  console.log(`${st}:\n  without the cut: ${card(rows[st][0])}\n  with the cut:    ${card(rows[st][1])}`);
}
