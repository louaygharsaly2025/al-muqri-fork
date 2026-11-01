/* Al-Muqri letter scorer (ported from quran-qari's letter_clues and
   judge.features, verified vs Python on the exam clips).
   Input: the model's log-probs for one recording (frames x [blank, symbols...],
   the model's own symbols) and the verse as read, in those symbols.
   Output, per sound: GOP (how much better the expected sound explains its
   frames than the best other sound does; 0 = said, very negative = not), how
   many frames it was held, whether the model's own write-down differs there,
   and the 27 clue rows the letter weights read. The weights are separate. */
(function (global) {
  "use strict";

  const NEG_INF = -1e30;
  const ALPHA = 9.0;            // duration shortfall (log units) -> GOP scale
  const MUNFASIL = "3";         // madd munfasil / 'aridh: short only below a natural madd
  const SIL = "<sil>";
  const EPS = "\u0000eps";
  const LONG_VOWELS = new Set(["aː", "iː", "uː", "aːˤ", "iːˤ", "uːˤ"]);
  const SHORT = new Set(["a", "i", "u"]);
  const LONG = new Set(["aː", "iː", "uː"]);
  const HEAVY_V = new Set(["aˤ", "iˤ", "uˤ", "aːˤ", "iːˤ", "uːˤ"]);
  const EMPH = new Set(["sˤ", "dˤ", "tˤ", "ðˤ", "q", "x", "ɣ", "lˤ"]);
  const NASAL = new Set(["n", "m", "ŋ̃"]);
  // A sound the alignment could give no frames: its deletion cost, as a GOP.
  const SHORT_VOWELS = new Set(["a", "i", "u", "aˤ", "iˤ", "uˤ"]);
  function deleteCost(s) { return SHORT_VOWELS.has(s) ? 3.5 : 5.0; }

  let SYMBOLS = [];             // the model's symbols, blank left out
  let INDEX = new Map();
  let NORMS = {};               // expected log length per ghunnah / madd key
  function setVocab(vocab) {    // the model's vocab: ["<blank>", ...symbols]
    SYMBOLS = vocab.slice(1);
    INDEX = new Map(SYMBOLS.map((s, i) => [s, i]));
  }
  function setNorms(norms) { NORMS = norms || {}; }

  function median(xs) {
    const a = Array.from(xs).sort((p, q) => p - q), n = a.length;
    if (!n) return NaN;
    return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
  }
  // numpy's percentile (linear), down to its way of interpolating.
  function percentile(xs, q) {
    const a = Array.from(xs).sort((p, r) => p - r);
    const h = (q / 100) * (a.length - 1), lo = Math.floor(h), t = h - lo;
    if (lo + 1 >= a.length) return a[a.length - 1];
    const d = a[lo + 1] - a[lo];
    return t >= 0.5 ? a[lo + 1] - d * (1 - t) : a[lo] + d * t;
  }

  // The laptop's loudness step before the model (dsp.normalise_rms): the
  // whole stretch to -23 dBFS RMS, clipped to [-1, 1]. With `ref`, the gain
  // is taken from `ref` instead (a piece of a phrase, levelled by the whole
  // phrase heard so far).
  function normaliseRms(x, ref) {
    const r = ref || x;
    let s = 0;
    for (let i = 0; i < r.length; i++) s += r[i] * r[i];
    const rms = r.length ? Math.sqrt(s / r.length) : 0;
    if (!(rms > 0)) return Float32Array.from(x);
    const g = Math.pow(10, -23 / 20) / rms;
    return Float32Array.from(x, v => Math.max(-1, Math.min(1, v * g)));
  }

  // The model's raw output (MuqriNative.logProbs) as the weights learned it:
  // the laptop renormalises it once more and floors each probability at
  // 1e-12 (log -27.6) before scoring, so the phone must too.
  const FLOOR = Math.fround(1e-12);
  function fromModel(raw, T, C) {
    const out = new Float32Array(T * C);
    for (let t = 0; t < T; t++) {
      const o = t * C;
      let m = -Infinity, sum = 0;
      for (let k = 0; k < C; k++) if (raw[o + k] > m) m = raw[o + k];
      for (let k = 0; k < C; k++) { out[o + k] = Math.exp(Math.fround(raw[o + k] - m)); sum += out[o + k]; }
      sum = Math.fround(sum);
      for (let k = 0; k < C; k++) out[o + k] = Math.log(Math.max(Math.fround(out[o + k] / sum), FLOOR));
    }
    return out;
  }

  // The blank column dropped and the rest renormalised, kept in 32-bit as
  // the Python scorer keeps it.
  function posteriors(lp, T, C, temperature) {
    const S = C - 1, post = new Float32Array(T * S);
    const temp = temperature && temperature !== 1 ? temperature : 1;
    const row = new Float32Array(S);
    for (let t = 0; t < T; t++) {
      let m = -Infinity;
      for (let k = 0; k < S; k++) {
        row[k] = lp[t * C + k + 1] / temp;
        if (row[k] > m) m = row[k];
      }
      let sum = 0;
      for (let k = 0; k < S; k++) sum += Math.exp(row[k] - m);
      const lse = Math.fround(m + Math.log(sum));
      for (let k = 0; k < S; k++) post[t * S + k] = row[k] - lse;
    }
    return post;
  }

  // Forced alignment: each sound of the verse, in order, takes a run of
  // frames (Viterbi, no sound skipped while there are frames for it).
  // Returns each sound's [start, end) frames; [0, 0) for a sound left none.
  function forceAlign(post, T, S, ref) {
    const N = ref.length;
    const col = ref.map(s => (INDEX.has(s) ? INDEX.get(s) : -1));
    const best = new Float64Array((T + 1) * N).fill(NEG_INF);
    const from = new Int32Array((T + 1) * N).fill(-1);
    const emit = (t, j) => (col[j] < 0 ? 0 : post[t * S + col[j]]);
    best[N] = emit(0, 0);
    from[N] = 0;
    for (let t = 2; t <= T; t++) {
      const prev = (t - 1) * N, cur = t * N, top = Math.min(t, N);
      for (let j = 0; j < top; j++) {
        const stay = best[prev + j];
        const advance = j > 0 ? best[prev + j - 1] : NEG_INF;
        if (stay >= advance) {
          if (stay > NEG_INF / 2) { best[cur + j] = stay + emit(t - 1, j); from[cur + j] = j; }
        } else if (advance > NEG_INF / 2) {
          best[cur + j] = advance + emit(t - 1, j); from[cur + j] = j - 1;
        }
      }
    }
    // The path must end on the last sound; failing that, the best end.
    let j = N - 1;
    const last = T * N;
    if (best[last + j] <= NEG_INF / 2) {
      j = 0;
      for (let k = 1; k < N; k++) if (best[last + k] > best[last + j]) j = k;
    }
    const occupied = new Int32Array(T + 1);
    for (let t = T; t >= 1 && j >= 0; t--) {
      occupied[t] = j;
      const p = from[t * N + j];
      if (p < 0) break;
      j = p;
    }
    const spans = [];
    for (let k = 0; k < N; k++) spans.push([-1, 0]);
    for (let t = 1; t <= T; t++) {
      const s = spans[occupied[t]];
      if (s[0] < 0) s[0] = t - 1;
      s[1] = t;
    }
    for (const s of spans) if (s[0] < 0) { s[0] = 0; s[1] = 0; }
    return spans;
  }

  // GOP per sound: the mean over its frames of log P(expected) - max log P.
  function frameGop(post, T, S, ref, spans) {
    const bestOf = new Float32Array(T);
    for (let t = 0; t < T; t++) {
      let m = -Infinity;
      for (let k = 0; k < S; k++) if (post[t * S + k] > m) m = post[t * S + k];
      bestOf[t] = m;
    }
    return ref.map((s, j) => {
      const [a, b] = spans[j];
      if (b - a <= 0) return -deleteCost(s);
      if (!INDEX.has(s)) return 0;
      const c = INDEX.get(s);
      let sum = 0;
      for (let t = a; t < b; t++) sum += Math.fround(post[t * S + c] - bestOf[t]);
      return sum / (b - a);
    });
  }

  // Needleman-Wunsch (match +1, mismatch and gap -1; diagonal, then a gap
  // in `other`, then a gap in `ref`), as quran-qari's mdd.align.
  function align(ref, other) {
    const n = ref.length, m = other.length, W = n + 1;
    const sc = new Int32Array((m + 1) * W);
    for (let i = 0; i <= m; i++) sc[i * W] = -i;
    for (let j = 0; j <= n; j++) sc[j] = -j;
    const ms = (a, b) => (a === b ? 1 : -1);
    for (let i = 1; i <= m; i++) {
      for (let j = 1; j <= n; j++) {
        sc[i * W + j] = Math.max(sc[(i - 1) * W + j - 1] + ms(ref[j - 1], other[i - 1]),
                                 sc[(i - 1) * W + j] - 1, sc[i * W + j - 1] - 1);
      }
    }
    const a1 = [], a2 = [];
    let i = m, j = n;
    while (i > 0 && j > 0) {
      const cur = sc[i * W + j];
      if (cur === sc[(i - 1) * W + j - 1] + ms(ref[j - 1], other[i - 1])) {
        a1.push(ref[j - 1]); a2.push(other[i - 1]); i--; j--;
      } else if (cur === sc[i * W + j - 1] - 1) {
        a1.push(ref[j - 1]); a2.push(EPS); j--;
      } else {
        a1.push(EPS); a2.push(other[i - 1]); i--;
      }
    }
    while (j > 0) { a1.push(ref[j - 1]); a2.push(EPS); j--; }
    while (i > 0) { a1.push(EPS); a2.push(other[i - 1]); i--; }
    return [a1.reverse(), a2.reverse()];
  }

  // Per sound of the verse: did `other` depart from it? An added sound marks
  // the sound it follows (the first, at the very start).
  function referenceFlags(ref, other) {
    const [a1, a2] = align(ref, other);
    const flags = ref.map(() => false);
    let k = -1;
    for (let p = 0; p < a1.length; p++) {
      if (a1[p] !== EPS) {
        k++;
        if (a2[p] !== a1[p]) flags[k] = true;
      } else {
        const at = k >= 0 ? k : 0;
        if (at < ref.length) flags[at] = true;
      }
    }
    return flags;
  }

  // What the model WROTE DOWN (best class per frame, repeats merged, blanks
  // and silence dropped), compared with the verse sound by sound.
  function writtenDown(lp, T, C) {
    const heard = [];
    let prev = -1;
    for (let t = 0; t < T; t++) {
      let k = 0;
      for (let c = 1; c < C; c++) if (lp[t * C + c] > lp[t * C + k]) k = c;
      if (k !== prev && k !== 0 && SYMBOLS[k - 1] !== SIL) heard.push(SYMBOLS[k - 1]);
      prev = k;
    }
    return heard;
  }
  function writeDown(lp, T, C, ref) { return referenceFlags(ref, writtenDown(lp, T, C)); }

  // WHERE THE VERSE SITS in a recording, by the model's write-down. Sounds it
  // wrote before the verse's first sound or after its last -- a breath, the
  // next verse begun, a ta'awwudh said in the same breath -- are cut off, so
  // forced alignment does not pile them onto the verse's first or last word
  // (ٱلْمُسْتَقِيمَ went red with a stray "m a ʔ" after it). A held last sound
  // written twice stays; so does everything when there is nothing extra.
  // The write-down is lined up with the verse whole, its own ends free.
  // Returns [from, to) in frames.
  function verseSpan(lp, T, C, ref, minAfter) {
    const em = [];                       // each written sound and its frames
    let prev = -1;
    for (let t = 0; t < T; t++) {
      let k = 0;
      for (let c = 1; c < C; c++) if (lp[t * C + c] > lp[t * C + k]) k = c;
      if (k !== 0 && SYMBOLS[k - 1] !== SIL) {
        if (k !== prev) em.push({ s: SYMBOLS[k - 1], from: t, to: t + 1 });
        else em[em.length - 1].to = t + 1;
      }
      prev = k;
    }
    const m = em.length, n = ref.length, W = n + 1;
    if (!m || !n) return [0, T];
    const sc = new Int32Array((m + 1) * W);
    for (let j = 0; j <= n; j++) sc[j] = -j;              // sounds before: free
    for (let i = 1; i <= m; i++) {
      for (let j = 1; j <= n; j++) {
        sc[i * W + j] = Math.max(sc[(i - 1) * W + j - 1] + (em[i - 1].s === ref[j - 1] ? 1 : -1),
                                 sc[i * W + j - 1] - 1, sc[(i - 1) * W + j] - 1);
      }
    }
    let end = m;                                        // sounds after: free (keep more on a tie)
    for (let i = m - 1; i >= 1; i--) if (sc[i * W + n] > sc[end * W + n]) end = i;
    let i = end, j = n;
    while (j > 0 && i > 0) {
      const cur = sc[i * W + j];
      if (cur === sc[(i - 1) * W + j - 1] + (em[i - 1].s === ref[j - 1] ? 1 : -1)) { i--; j--; }
      else if (cur === sc[i * W + j - 1] - 1) j--;
      else i--;
    }
    const start = i;
    if (start >= end) return [0, T];
    let last = end;
    while (last < m && em[last].s === em[end - 1].s) last++;   // a held last sound
    const from = start > 0 ? Math.min(em[start].from - 1, em[start - 1].to + 2) : 0;
    const to = m - last >= (minAfter || 1) ? Math.max(em[last - 1].to + 1, em[last].from - 2) : T;
    return [Math.max(0, from), Math.min(T, to)];
  }

  // The duration check: a ghunnah (a run of 2+ m/n) or a madd held shorter
  // than expected, for this reciter's pace, gets a GOP-scale score -- alone
  // for a ghunnah (GOP cannot hear its length), the worse of the two for a
  // madd. `grades`: each sound's madd count, or null (madd not judged).
  function durationApply(gop, ref, frames, grades) {
    const out = gop.slice();
    const n = Math.min(ref.length, frames.length);
    const held = [];
    for (let k = 0; k < n; k++) if (frames[k] > 0) held.push(frames[k]);
    const rate = held.length ? median(held) : 1.0;
    for (let i = 0; i < n;) {
      const s = ref[i];
      let e = i;
      while (e + 1 < n && ref[e + 1] === s) e++;
      let kind = null, key = null;
      if ((s === "m" || s === "n") && e > i) { kind = "ghunnah"; key = s + "x" + (e - i + 1); }
      else if (LONG_VOWELS.has(s) && grades && e < grades.length) {
        kind = "madd"; key = s + grades[i] + "x" + (e - i + 1);
        if (grades[i] === MUNFASIL) key = key.replace(MUNFASIL + "x", "2x");
      }
      if (kind && Object.prototype.hasOwnProperty.call(NORMS, key) && e < out.length) {
        let sum = 0;
        for (let k = i; k <= e; k++) sum += frames[k];
        const d = -ALPHA * Math.max(0, NORMS[key] - Math.log(Math.max(sum / rate, 0.05)));
        for (let k = i; k <= e; k++) out[k] = kind === "ghunnah" ? d : Math.min(out[k], d);
      }
      i = e + 1;
    }
    return out;
  }

  // The 27 clues per sound the letter weights read (judge.features).
  function features(c) {
    const g = c.gop, raw = c.gopRaw, fr = c.frames, sym = c.sym, n = g.length;
    const grade = c.grades || [];
    const wr = c.write || [];
    if (!n) return [];
    const vow = [];
    for (let k = 0; k < n; k++) if (SHORT.has(sym[k])) vow.push(fr[k]);
    const tempo = Math.max(vow.length ? median(vow) : median(fr), 1.0);
    const pad = [0, 0, ...g, 0, 0];
    const med = median(g), low = percentile(g, 10);
    const rows = [];
    for (let k = 0; k < n; k++) {
      const s = sym[k];
      const run = (k > 0 && sym[k - 1] === s) || (k + 1 < n && sym[k + 1] === s);
      const madd = grade[k];
      rows.push([
        g[k], raw[k], g[k] - raw[k],
        fr[k], fr[k] / tempo, Math.log1p(fr[k]),
        +!!wr[k], k ? +!!wr[k - 1] : 0, k + 1 < n ? +!!wr[k + 1] : 0,
        pad[k + 1], pad[k + 3], Math.min(pad[k], pad[k + 1], pad[k + 2], pad[k + 3], pad[k + 4]),
        +SHORT.has(s), +LONG.has(s), +HEAVY_V.has(s), +EMPH.has(s), +NASAL.has(s),
        +(s === "ʔ"), +run,
        madd && LONG.has(s) ? parseFloat(madd) : 0,
        INDEX.has(s) ? INDEX.get(s) : SYMBOLS.length,
        med, low, n, k / Math.max(n - 1, 1), +(k < 3), +(k >= n - 3),
      ]);
    }
    return rows;
  }

  // THE LETTER WEIGHTS (letter_weights.json): boosted trees that turn each
  // sound's 27 clues into one mistake score, as learned in Python. A split
  // on the sound itself (a category) goes left for the sounds in its set,
  // right for the other sounds seen while learning; anything else is missing.
  let WEIGHTS = null;
  function setWeights(w) {      // the file also carries the model's vocab and the duration norms
    WEIGHTS = w;
    if (w.vocab) setVocab(w.vocab);
    if (w.norms) setNorms(w.norms);
  }
  function inSet(bits, v) { return (bits[v >>> 5] >>> (v & 31)) & 1; }
  function treeValue(nodes, x) {
    let nd = nodes[0];
    while (nd.length > 1) {
      const f = nd[0], v = x[f], missLeft = nd[4] === 1, cat = nd[5];
      let left;
      if (Number.isNaN(v)) left = missLeft;
      else if (cat >= 0) {
        const b = Math.trunc(v) & 255;
        if (v < 0) left = missLeft;
        else if (inSet(WEIGHTS.category_sets[cat], b)) left = true;
        else if (inSet(WEIGHTS.known[f], b)) left = false;
        else left = missLeft;
      } else left = v <= nd[1];
      nd = nodes[left ? nd[2] : nd[3]];
    }
    return nd[0];
  }
  // The trees read the clues in their own order: input j is clue
  // `columns[j]`, a category input as its place among the sounds seen while
  // learning (missing when not seen).
  function treeInput(row) {
    const cols = WEIGHTS.columns;
    return cols.map((c, j) => {
      const cats = WEIGHTS.categories[j];
      if (!cats) return row[c];
      const k = cats.indexOf(row[c]);
      return k >= 0 ? k : NaN;
    });
  }
  // One mistake score (0..1, higher = more likely wrong) per clue row.
  function letterScores(rows) {
    return rows.map(row => {
      const x = treeInput(row);
      let raw = WEIGHTS.baseline;
      for (const t of WEIGHTS.trees) raw += treeValue(t, x);
      return 1 / (1 + Math.exp(-raw));
    });
  }
  // The saved cut-off for "stricter" / "normal" / "quieter": flag above it.
  function cutoff(strictness) {
    const t = WEIGHTS.strictness[strictness] ?? WEIGHTS.strictness.normal;
    return WEIGHTS.cutoffs[String(t)];
  }

  // THE VERSES (verse_sounds.json): each verse's sounds as the weights
  // learned them, one character per sound, its madd counts, and the first
  // sound of each word as the app numbers its words.
  let VERSES = null, DECODE = null;
  function setVerses(v) {
    VERSES = v;
    DECODE = new Map(v.alphabet.split("").map((ch, k) => [ch, v.symbols[k]]));
  }
  function verse(surah, ayah) {
    const e = VERSES && VERSES.verses[surah + ":" + ayah];
    if (!e) return null;
    return { ref: e[0].split("").map(ch => DECODE.get(ch)), grades: e[1] ? e[1].split("") : null,
             starts: e[2] || null };
  }

  // One recording of a whole verse: which sounds to mark.
  function judgeVerse(lp, T, C, surah, ayah, strictness, opts) {
    const v = verse(surah, ayah);
    if (!v || !WEIGHTS) return null;
    const clues = letterClues(lp, T, C, v.ref, v.grades, opts);
    if (!clues) return null;
    const scores = letterScores(clues.features), cut = cutoff(strictness);
    return { ref: v.ref, scores, cutoff: cut, flagged: scores.map(s => s > cut), clues };
  }

  // One recording. `lp`: the model's log-probs, frames x C (blank first),
  // flat. `ref`: the verse as read. `grades`: madd count per sound or null.
  // Returns null when there is nothing to line up.
  function letterClues(lp, T, C, ref, grades, opts) {
    if (C - 1 !== SYMBOLS.length) throw new Error("log-probs have " + (C - 1) +
      " symbols, the vocab " + SYMBOLS.length);
    if (!T || !ref.length) return null;
    const S = C - 1;
    const post = posteriors(lp, T, C, opts && opts.temperature);
    const spans = forceAlign(post, T, S, ref);
    const gopRaw = frameGop(post, T, S, ref, spans);
    const frames = spans.map(([a, b]) => b - a);
    const gop = Object.keys(NORMS).length ? durationApply(gopRaw, ref, frames, grades) : gopRaw.slice();
    const write = writeDown(lp, T, C, ref);
    const clues = { gop, gopRaw, frames, sym: ref, write, grades, spans };
    clues.features = features(clues);
    return clues;
  }

  global.MuqriScorer = { setVocab, setNorms, setWeights, setVerses, verse, normaliseRms, fromModel,
                         writtenDown, verseSpan, letterClues, features, letterScores, cutoff, judgeVerse,
                         forceAlign, referenceFlags, durationApply, deleteCost };
})(typeof window !== "undefined" ? window : globalThis);
