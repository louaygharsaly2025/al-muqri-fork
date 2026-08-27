/* Al-Muqri on-device engine logic (ported from app.py, verified vs Python).
   Handles: CTC decode of phoneme logits, edit-ops diff, per-word judging.
   Model inference (onnxruntime-web) is wired separately in index.html. */
(function (global) {
  "use strict";

  const HARAKAT = new Set("ًٌٍَُِّْٰ".split(""));
  const MADD    = new Set("اۦۥيو".split(""));
  // Judging strictness. Defaults are the shipped values; the Settings screen
  // overrides them via setConfig() and persists the result.
  const DEFAULTS = {
    passRate: 0.25,     // share of a word's phonemes allowed wrong (shape)
    harakaDrop: 2,      // dropped harakat tolerated before a vowel error
    maddLimit: 1,       // madd length errors tolerated (1 = any madd error fails)
    strictVowel: true,  // any substituted haraka fails the word outright
    strictLetter: true, // any substituted LETTER fails the word outright
    placeTol: 0.35,     // max edit cost per heard phoneme for a free-mode match
    placeMin: 12,       // shortest phrase that can be placed at all (phonemes)
    placeMargin: 0.12,  // a WEAK best region must beat the next one by this
    placeSure: 0.15,    // at or below this cost a match is strong enough to
                        // stand on its own, repeats in the text notwithstanding
    slack: 12,          // live-mode alignment look-ahead
    // Length-aware trust, back-ported from app.py authoritative_rate_for.
    // A flat threshold treats a 12-phoneme fragment and a 60-phoneme line as
    // equally believable, but a short chunk could plausibly fit in several
    // places, so it has to match more cleanly before it is trusted.
    // Interpolated between these two at placeLongLen phonemes.
    shortRate: 0.30,    // trust needed at placeMin phonemes
    longRate: 0.38,     // trust needed at placeLongLen or more
    placeLongLen: 40
  };

  // How clean a match must be for a chunk of this length to be trusted.
  // Mirrors app.py authoritative_rate_for.
  function rateFor(n) {
    if (n >= CFG.placeLongLen) return CFG.longRate;
    if (n <= CFG.placeMin) return CFG.shortRate;
    const t = (n - CFG.placeMin) / (CFG.placeLongLen - CFG.placeMin);
    return CFG.shortRate + t * (CFG.longRate - CFG.shortRate);
  }
  const CFG = Object.assign({}, DEFAULTS);
  function setConfig(c) {
    for (const k in DEFAULTS) if (c && c[k] !== undefined && c[k] !== null) CFG[k] = c[k];
  }
  function getConfig() { return Object.assign({}, CFG); }
  const PASS_RATE = DEFAULTS.passRate;   // kept for the exported constant

  let VOCAB = null;                 // id -> phoneme symbol
  function setVocab(v) { VOCAB = v; }

  // Map already-CTC-collapsed phoneme ids (from the native runtime) to symbols.
  function phonemesFromIds(ids) {
    let out = "";
    for (const id of ids) out += (VOCAB && VOCAB[id]) ? VOCAB[id] : "";
    return out;
  }

  // CTC decode: argmax per frame -> collapse repeats -> drop blank(0) -> symbols
  function decodePhonemes(logits, frames, classes) {
    // logits: Float32Array length frames*classes (row-major)
    let out = "", prev = 0;
    for (let t = 0; t < frames; t++) {
      let best = 0, bestv = -Infinity, base = t * classes;
      for (let c = 0; c < classes; c++) {
        const v = logits[base + c];
        if (v > bestv) { bestv = v; best = c; }
      }
      if (best === 0) { prev = 0; continue; }   // blank
      if (best === prev) continue;              // collapse consecutive
      out += VOCAB ? VOCAB[best] : "";
      prev = best;
    }
    return out;
  }

  // Levenshtein edit ops (match/replace/delete/insert), same backtrace as Python
  function editOps(a, b) {
    const n = a.length, m = b.length;
    const dp = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
    for (let i = 0; i <= n; i++) dp[i][0] = i;
    for (let j = 0; j <= m; j++) dp[0][j] = j;
    for (let i = 1; i <= n; i++) {
      const ai = a[i - 1];
      for (let j = 1; j <= m; j++) {
        dp[i][j] = ai === b[j - 1] ? dp[i - 1][j - 1]
          : 1 + Math.min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]);
      }
    }
    const ops = []; let i = n, j = m;
    while (i > 0 || j > 0) {
      if (i > 0 && j > 0 && a[i - 1] === b[j - 1] && dp[i][j] === dp[i - 1][j - 1]) {
        ops.push(["match", i - 1, j - 1]); i--; j--;
      } else if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + 1) {
        ops.push(["replace", i - 1, j - 1]); i--; j--;
      } else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
        ops.push(["delete", i - 1, j]); i--;
      } else {
        ops.push(["insert", i, j - 1]); j--;
      }
    }
    ops.reverse();
    return ops;
  }

  // Which word owns the phoneme at `pos`. `ch` is that phoneme, when the caller
  // has it.
  //
  // The spans put a word's FINAL connecting haraka at the START of the next
  // word's span: الرحمٰنِ الرحيمِ slices as ["ءَررَحمَاان", "ِررَحِۦۦم"], and the
  // kasra ending الرحمٰن sits at the front of الرحيم. Blaming a boundary error on
  // BOTH words -- which is what this used to do -- reported one mistake twice:
  // reciting الرحمٰنُ produced the identical "الصواب كسرة وأنت نطقت ضمة" on both
  // words, when only the first was misread. A haraka on the boundary belongs to
  // the word that ENDS there; anything else belongs to the word that starts.
  function ownersOf(spans, pos, ch) {
    for (let i = 0; i < spans.length; i++) {
      const a = spans[i][0], b = spans[i][1];
      if (a <= pos && pos < b) {
        if (pos === a && i > 0 && ch !== undefined && HARAKAT.has(ch)) return [i - 1];
        if (pos === a && i > 0 && ch === undefined) return [i - 1, i];  // legacy
        return [i];
      }
    }
    return []; // (fallback owner omitted; matches when spans are contiguous)
  }

  // word_map.edge_forms entry for word w, or null when unavailable.
  function edgeOf(edges, w) {
    if (!edges || w < 0 || w >= edges.length || !edges[w]) return null;
    const e = edges[w];
    return [e[0] | 0, e[1] || "", e[2] | 0, e[3] || ""];
  }

  // One ayah's contribution to a selection: its text, and who owns it.
  //
  // The stored phonemes are the CONNECTED form of the whole ayah — the
  // phonetizer assumes the reciter began at word 0 and stopped on the last
  // word. A selection begins and ends somewhere else, so its two OUTER edges
  // carry sounds the reciter never makes: the previous word's final haraka,
  // its madd repeats, gemination from idgham, and at the tail the next word's
  // onset. INTERIOR seams need no correction — they are connected speech and
  // the reciter really does run them together.
  //
  // `edges` says exactly how much to cut off each outer edge and what to put
  // back. Where it has no entry — the phonetizer raises on some isolated
  // fragments — fall back to the older heuristic of dropping a single leading
  // haraka, which is what this used to do everywhere.
  //
  // Returns { text, track, headExact, tailExact }; track holds one owner list
  // per character of text, and the caller appends the trailing sentinel.
  function spanPiece(phonemes, spans, wFrom, wTo, edges, useHead, useTail, key) {
    let a = spans[wFrom][0], b = spans[wTo][1];
    let head = "", tail = "", headExact = false, tailExact = false;

    const he = useHead ? edgeOf(edges, wFrom) : null;
    const te = useTail ? edgeOf(edges, wTo) : null;
    const na = a + (he ? he[0] : 0);
    const nb = b - (te ? te[2] : 0);
    if (na < nb) {
      if (he) { a = na; head = he[1]; headExact = true; }
      if (te) { b = nb; tail = te[3]; tailExact = true; }
    }
    if (useHead && !headExact && a < b && HARAKAT.has(phonemes[a])) a++;

    const first = key ? key(wFrom) : wFrom;
    const last = key ? key(wTo) : wTo;
    const track = [];
    for (let i = 0; i < head.length; i++) track.push([first]);
    for (let pos = a; pos < b; pos++) {
      // This phoneme is INSIDE the selection's target, so a word the reciter
      // actually said has to own it. ownersOf applies the connected-speech
      // rule — a haraka at a span's start belongs to the word that ENDS there
      // — which is right mid-ayah and wrong at a selection's edge, where no
      // previous word is in scope: the reciter starts here, so the onset is
      // theirs. Filtering those out instead of clamping charged the error to
      // NOBODY and it went unreported (measured: 176 undetected vowel
      // substitutions, 189 undetected dropped vowels).
      const owners = [];
      for (let w of ownersOf(spans, pos, phonemes[pos])) {
        w = w < wFrom ? wFrom : (w > wTo ? wTo : w);
        if (owners.indexOf(w) < 0) owners.push(w);
      }
      track.push(key ? owners.map(key) : owners);
    }
    for (let i = 0; i < tail.length; i++) track.push([last]);
    return { text: head + phonemes.slice(a, b) + tail, track: track,
             headExact: headExact, tailExact: tailExact };
  }

  // Tally every owner over one aligned utterance. Returns { owner: tally }.
  //
  // Edge forgiveness is a SAFETY NET for edges spanPiece could not correct
  // exactly. Ibtidaa: starting here realises hamzat al-wasl, so a hamza or its
  // haraka at the very front is correct, not extra. Waqf: stopping here
  // silences the final vowel and may lengthen the madd before it.
  //
  // Where the edge WAS corrected exactly there is nothing left to forgive, and
  // forgiving anyway would hide real mistakes — so the caller turns it off.
  // The one exception is trailing madd: madd 'aarid is genuinely 2, 4 or 6
  // counts at the reciter's discretion while the stored form commits to one
  // (madd_aared_len=2), so an exact tail still forgives madd LENGTH but no
  // longer forgives a wrong final vowel.
  //
  // Only vowels and madd letters are ever forgiven; a wrong CONSONANT at
  // either edge still fails.
  function judgeSpan(target, track, heard, forgiveHead, forgiveTail) {
    const ops = editOps(target, heard);
    const lastI = target.length - 1;
    const tally = {};
    for (const [op, ii, jj] of ops) {
      const e = (ii >= 0 && ii < target.length) ? target[ii] : "";
      const g = (jj >= 0 && jj < heard.length) ? heard[jj] : "";
      let forgiven = false;
      if (op !== "match") {
        if (forgiveHead && op === "insert" && ii <= 0 &&
            (g === "ء" || HARAKAT.has(g))) {
          forgiven = true;
        } else if (forgiveTail && ii >= lastI) {
          forgiven = forgiveTail === "madd"
            ? (MADD.has(e) || MADD.has(g))
            : (HARAKAT.has(e) || MADD.has(e) || HARAKAT.has(g) || MADD.has(g));
        }
      }
      const owners = (ii >= 0 && ii < track.length) ? track[ii] : [];
      for (const w of owners) {
        const t = tally[w] || (tally[w] = { ok: 0, bad: 0, exp: "", got: "", vowel: false, madd: 0, hdrop: 0, cons: false });
        if (op === "match" || forgiven) { t.ok++; }
        else {
          t.bad++;
          if (e) t.exp += e;
          if (g) t.got += g;
          if (op === "replace" && (HARAKAT.has(e) || HARAKAT.has(g))) t.vowel = true;
          // A swapped LETTER is a wrong letter, not a nuance. passRate alone
          // cannot catch it: one error in a 5-phoneme word is 20%, under the
          // 25% threshold, so a single wrong letter used to pass. Fail it
          // outright, the way strictVowel already fails a swapped haraka.
          if (op === "replace" && e && g && !HARAKAT.has(e) && !HARAKAT.has(g))
            t.cons = true;
          // Dropped/added harakat are real vowel errors too — previously only
          // substitutions counted, so slurring vowels away went unnoticed.
          if ((op === "delete" || op === "insert") && (HARAKAT.has(e) || HARAKAT.has(g))) t.hdrop++;
          if ((op === "delete" || op === "insert") && (MADD.has(e) || MADD.has(g))) t.madd++;
        }
      }
    }
    return tally;
  }

  // Judge a selection [wFrom..wTo] of one ayah. Mirrors app.py /selection.
  //   phonemes: full ayah phoneme string;  spans: [[a,b],...] per word
  //   heard: decoded phoneme string of the recitation
  //   edges: per-word [hskip, head, tskip, tail] from word_map.edge_forms
  function judgeSelection(phonemes, spans, heard, wFrom, wTo, edges) {
    wFrom = Math.max(0, Math.min(wFrom, spans.length - 1));
    wTo   = Math.max(wFrom, Math.min(wTo, spans.length - 1));
    const p = spanPiece(phonemes, spans, wFrom, wTo, edges, true, true, null);
    const target = p.text;
    const tally = judgeSpan(target, p.track.concat([[]]), heard,
                            !p.headExact, p.tailExact ? "madd" : "full");
    const results = [];
    for (let w = wFrom; w <= wTo; w++) {
      const t = tally[w];
      // The user explicitly selected these words and recited them. If nothing
      // aligned to a word, that is a failed attempt — NOT "no information".
      // Returning "unknown" here let a stale green survive a bad recitation.
      if (!t || (t.ok + t.bad) === 0) {
        results.push({ word_idx: w, status: "bad", kind: "missing",
                       expected: phonemes.slice(spans[w][0], spans[w][1]).slice(0, 14),
                       heard: "" });
        continue;
      }
      const rate = t.bad / (t.ok + t.bad);
      const vowelBad = (CFG.strictVowel && t.vowel) || t.hdrop >= CFG.harakaDrop;
      const letterBad = CFG.strictLetter && t.cons;
      const bad = rate > CFG.passRate || vowelBad || letterBad || t.madd >= CFG.maddLimit;
      let k = "ok";
      if (bad) k = (letterBad || rate > CFG.passRate) ? "shape" : (vowelBad ? "vowel" : "madd");
      results.push({ word_idx: w, status: bad ? "bad" : "good", kind: k,
                     expected: t.exp.slice(0, 14), heard: t.got.slice(0, 14) });
    }
    return results;
  }

  // Live (continuous) judging: align a phrase's heard phonemes to the page's
  // concatenated target starting at `fromPos`, judge only the words the
  // alignment fully passed, and report how far we consumed so the next phrase
  // resumes there. `spans` are page-absolute [a,b] per word.
  function judgeLive(phon, spans, heard, fromPos) {
    const slack = CFG.slack;
    const to = Math.min(phon.length, fromPos + heard.length + slack);
    const target = phon.slice(fromPos, to);
    const ops = editOps(target, heard);
    let lastMatchAbs = fromPos;
    const tally = {};
    for (const [op, ii, jj] of ops) {
      const pos = fromPos + ii;
      if (op === "match") lastMatchAbs = Math.max(lastMatchAbs, pos + 1);
      for (const w of ownersOf(spans, pos, phon[pos])) {
        const t = tally[w] || (tally[w] = { ok: 0, bad: 0, exp: "", got: "", vowel: false, madd: 0, hdrop: 0, cons: false });
        if (op === "match") { t.ok++; }
        else {
          t.bad++;
          const e = ii < target.length ? target[ii] : "";
          const g = jj < heard.length ? heard[jj] : "";
          if (e) t.exp += e;
          if (g) t.got += g;
          if (op === "replace" && (HARAKAT.has(e) || HARAKAT.has(g))) t.vowel = true;
          // A swapped LETTER is a wrong letter, not a nuance. passRate alone
          // cannot catch it: one error in a 5-phoneme word is 20%, under the
          // 25% threshold, so a single wrong letter used to pass. Fail it
          // outright, the way strictVowel already fails a swapped haraka.
          if (op === "replace" && e && g && !HARAKAT.has(e) && !HARAKAT.has(g))
            t.cons = true;
          // Dropped/added harakat are real vowel errors too — previously only
          // substitutions counted, so slurring vowels away went unnoticed.
          if ((op === "delete" || op === "insert") && (HARAKAT.has(e) || HARAKAT.has(g))) t.hdrop++;
          if ((op === "delete" || op === "insert") && (MADD.has(e) || MADD.has(g))) t.madd++;
        }
      }
    }
    const results = [];
    let consumed = fromPos;
    for (let w = 0; w < spans.length; w++) {
      const a = spans[w][0], b = spans[w][1];
      if (b > lastMatchAbs) break;      // alignment hasn't reached this word yet
      if (a < fromPos) continue;        // judged in an earlier phrase
      const t = tally[w];
      if (!t || (t.ok + t.bad) < 2) { consumed = b; continue; }
      const rate = t.bad / (t.ok + t.bad);
      const vowelBad = (CFG.strictVowel && t.vowel) || t.hdrop >= CFG.harakaDrop;
      const letterBad = CFG.strictLetter && t.cons;
      const bad = rate > CFG.passRate || vowelBad || letterBad || t.madd >= CFG.maddLimit;
      let k = "ok";
      if (bad) k = (letterBad || rate > CFG.passRate) ? "shape" : (vowelBad ? "vowel" : "madd");
      results.push({ word: w, status: bad ? "bad" : "good", kind: k,
                     expected: t.exp.slice(0, 14), heard: t.got.slice(0, 14) });
      consumed = b;
    }
    return { results, consumed };
  }

  // Placement judging (free "read anywhere" live mode): align the heard phrase
  // to the BEST-matching region anywhere in the page's concatenated target
  // (semi-global: leading/trailing target is free), then judge the words that
  // region covers. Mirrors the PC behaviour where you can recite any part.
  function judgePlacement(phon, spans, heard) {
    const n = phon.length, m = heard.length;
    if (!m || !n) return { results: [], start: -1, end: -1 };
    const dp = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
    const bt = Array.from({ length: n + 1 }, () => new Uint8Array(m + 1)); // 0 diag,1 del-target,2 ins-heard
    for (let i = 0; i <= n; i++) dp[i][0] = 0;          // may start anywhere for free
    for (let j = 1; j <= m; j++) { dp[0][j] = j; bt[0][j] = 2; }
    for (let i = 1; i <= n; i++) {
      const pi = phon[i - 1];
      for (let j = 1; j <= m; j++) {
        let best = dp[i - 1][j - 1] + (pi === heard[j - 1] ? 0 : 1), b = 0;
        const cu = dp[i - 1][j] + 1; if (cu < best) { best = cu; b = 1; }
        const cl = dp[i][j - 1] + 1; if (cl < best) { best = cl; b = 2; }
        dp[i][j] = best; bt[i][j] = b;
      }
    }
    const nothing = why => ({ results: [], start: -1, end: -1, reason: why });
    // (a) A short phrase cannot be placed honestly. The page offers ~1500
    //     candidate end positions, so a handful of phonemes will always find
    //     somewhere that fits by luck alone.
    if (m < CFG.placeMin) return nothing("too-short");

    let iEnd = 0, bestc = Infinity;
    for (let i = 0; i <= n; i++) if (dp[i][m] < bestc) { bestc = dp[i][m]; iEnd = i; }

    // (b) "Best of ~1500 tries" is not evidence of a match: taking the minimum
    //     over that many candidate regions finds a good-looking score by chance
    //     even when the recitation is not on this page at all. That is what
    //     painted random words red in ayat the reciter never touched, so the
    //     absolute quality has to clear a real bar.
    if (bestc / m > CFG.placeTol) return nothing("no-match");

    // (c) A weak match must also be UNIQUELY best, or we cannot tell which
    //     region the reciter meant and would confidently mark the wrong ayah.
    //     But a STRONG match needs no such test, and applying it there was a
    //     bug: فبأي آلاء ربكما تكذبان repeats 31 times on its own page, so the
    //     correct page was rejected as "ambiguous" and an unrelated page that
    //     merely shared a prefix won by default. Text that repeats is not
    //     ambiguous -- every occurrence is the same words, judged the same way.
    if (bestc / m > CFG.placeSure) {
      let rival = Infinity;
      for (let i = 0; i <= n; i++) {
        if (Math.abs(i - iEnd) <= m) continue;    // same region as the winner
        if (dp[i][m] < rival) rival = dp[i][m];
      }
      if (rival < Infinity && (rival - bestc) / m < CFG.placeMargin)
        return nothing("ambiguous");
    }
    let i = iEnd, j = m; const ops = [];
    while (j > 0) {
      const b = bt[i][j];
      if (b === 0) { ops.push([pheq(phon, heard, i, j) ? "match" : "replace", i - 1, j - 1]); i--; j--; }
      else if (b === 1) { ops.push(["delete", i - 1, j]); i--; }
      else { ops.push(["insert", i, j - 1]); j--; }
    }
    ops.reverse();
    const start = i;
    const tally = {};
    for (const [op, ii, jj] of ops) {
      for (const w of ownersOf(spans, ii, phon[ii])) {
        const t = tally[w] || (tally[w] = { ok: 0, bad: 0, exp: "", got: "", vowel: false, madd: 0, hdrop: 0, cons: false });
        if (op === "match") { t.ok++; }
        else {
          t.bad++;
          const e = ii < phon.length ? phon[ii] : "";
          const g = jj < heard.length ? heard[jj] : "";
          if (e) t.exp += e;
          if (g) t.got += g;
          if (op === "replace" && (HARAKAT.has(e) || HARAKAT.has(g))) t.vowel = true;
          // A swapped LETTER is a wrong letter, not a nuance. passRate alone
          // cannot catch it: one error in a 5-phoneme word is 20%, under the
          // 25% threshold, so a single wrong letter used to pass. Fail it
          // outright, the way strictVowel already fails a swapped haraka.
          if (op === "replace" && e && g && !HARAKAT.has(e) && !HARAKAT.has(g))
            t.cons = true;
          // Dropped/added harakat are real vowel errors too — previously only
          // substitutions counted, so slurring vowels away went unnoticed.
          if ((op === "delete" || op === "insert") && (HARAKAT.has(e) || HARAKAT.has(g))) t.hdrop++;
          if ((op === "delete" || op === "insert") && (MADD.has(e) || MADD.has(g))) t.madd++;
        }
      }
    }
    const results = [];
    for (let w = 0; w < spans.length; w++) {
      const a = spans[w][0], b = spans[w][1];
      if (b <= start || a >= iEnd) continue;      // word not in the recited region
      const t = tally[w];
      if (!t || (t.ok + t.bad) < 2) continue;
      const rate = t.bad / (t.ok + t.bad);
      const vowelBad = (CFG.strictVowel && t.vowel) || t.hdrop >= CFG.harakaDrop;
      const letterBad = CFG.strictLetter && t.cons;
      const bad = rate > CFG.passRate || vowelBad || letterBad || t.madd >= CFG.maddLimit;
      let k = "ok";
      if (bad) k = (letterBad || rate > CFG.passRate) ? "shape" : (vowelBad ? "vowel" : "madd");
      results.push({ word: w, status: bad ? "bad" : "good", kind: k,
                     expected: t.exp.slice(0, 14), heard: t.got.slice(0, 14) });
    }
    return { results, start, end: iEnd, cost: bestc / m };
  }
  function pheq(phon, heard, i, j) { return phon[i - 1] === heard[j - 1]; }

  global.MuqriEngine = { setConfig, getConfig, DEFAULTS, setVocab, decodePhonemes, phonemesFromIds, editOps, ownersOf, judgeSelection, judgeLive, judgePlacement, PASS_RATE };
})(window);
