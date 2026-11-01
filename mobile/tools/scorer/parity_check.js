// Step 2 parity: scorer.js against the Python scorer on the exported clips.
//   node parity_check.js            (reads parity.json + parity_lp.bin here)
const fs = require("fs");
const path = require("path");
require("C:/Users/msicu/Quran_Teacher_v2/mobile/www/scorer.js");
const S = globalThis.MuqriScorer;

const here = __dirname;
const d = JSON.parse(fs.readFileSync(path.join(here, "parity.json"), "utf8"));
const buf = fs.readFileSync(path.join(here, "parity_lp.bin"));
const all = new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
S.setVocab(d.symbols);
S.setNorms(d.norms);

let badCost = 0;
for (const [s, c] of Object.entries(d.delete_cost)) if (S.deleteCost(s) !== c) { badCost++; console.log("delete cost", s, c, S.deleteCost(s)); }

const NAMES = ["GOP", "GOP raw", "timing effect", "frames", "frames/tempo", "log frames", "write",
  "write before", "write after", "GOP before", "GOP after", "lowest GOP near", "short", "long",
  "heavy vowel", "heavy letter", "nasal", "hamza", "run", "madd count", "sound", "clip median GOP",
  "clip low GOP", "clip length", "place", "first 3", "last 3"];
const colMax = new Array(27).fill(0);
let off = 0, clips = 0, sounds = 0, spanSame = 0, writeSame = 0, framesSame = 0;
let gopMax = 0, rawMax = 0, soundsOff = 0, worst = null;
const t0 = Date.now();
for (const c of d.clips) {
  const n = c.T * c.C;
  const lp = all.subarray(off, off + n);
  off += n;
  const r = S.letterClues(lp, c.T, c.C, c.ref, c.grades, { temperature: c.temperature });
  clips++; sounds += c.ref.length;
  if (JSON.stringify(r.spans) === JSON.stringify(c.spans)) spanSame++;
  if (JSON.stringify(r.frames) === JSON.stringify(c.frames)) framesSame++;
  if (JSON.stringify(r.write) === JSON.stringify(c.write)) writeSame++;
  for (let k = 0; k < c.ref.length; k++) {
    const dg = Math.abs(r.gop[k] - c.gop[k]), dr = Math.abs(r.gopRaw[k] - c.gop_raw[k]);
    if (dg > gopMax) { gopMax = dg; worst = { clip: clips - 1, k, js: r.gop[k], py: c.gop[k] }; }
    rawMax = Math.max(rawMax, dr);
    if (dg > 1e-4) soundsOff++;
    for (let f = 0; f < 27; f++) colMax[f] = Math.max(colMax[f], Math.abs(r.features[k][f] - c.features[k][f]));
  }
}
const ms = Date.now() - t0;
console.log(`clips ${clips}, sounds ${sounds}, delete-cost table ${badCost ? badCost + " differ" : "same"}`);
console.log(`same alignment (every sound's frames): ${spanSame}/${clips}`);
console.log(`same frames held: ${framesSame}/${clips};  same write-down flags: ${writeSame}/${clips}`);
console.log(`GOP largest gap ${gopMax.toExponential(2)}, GOP before timing ${rawMax.toExponential(2)}; sounds off by >1e-4: ${soundsOff}`);
if (worst) console.log("worst GOP:", JSON.stringify(worst));
console.log("clue columns, largest gap:");
console.log(NAMES.map((nm, f) => `  ${nm}: ${colMax[f].toExponential(1)}`).join("\n"));
console.log(`speed: ${(ms / clips).toFixed(1)} ms per clip (laptop, Node)`);
