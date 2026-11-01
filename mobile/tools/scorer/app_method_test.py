"""The Al-Muqri app's OWN way of judging, run on the laptop with two models:
the app's muaalem.onnx and amk_v18_int8, on the exam clips (test side).

The app's method (Quran_Teacher_v2/mobile): the clip is cut into 4-second
windows (at most four, 16 s), each window decoded greedily (best symbol per
frame, repeats and blanks dropped), the pieces joined, then engine.js
judgeSelection over the whole verse: edit ops against the verse's sounds and
per-word rules (more than 25% wrong, a swapped vowel, a swapped letter, two
dropped vowels, or one madd error fails the word).

muaalem.onnx runs EXACTLY as the phone does: raw audio, each window padded to
64,000 samples, only the frames of real audio decoded, the app's own verse
sounds and word spans (quran_targets.json). amk_v18_int8 runs as a port would:
loudness-normalised audio, each window as it is, the verse sounds the human
marks sit on, word spans from the phonetizer, and the same rules with this
model's vowels (a i u, heavy forms) as harakat and long vowels as madd.

Truth: a word is a mistake word when a human mark falls on one of its sounds.

    python app_method_test.py [limit] [cpu|cuda for int8]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq

ROOT = Path(r"C:/Users/msicu/quran-qari")
sys.path.insert(0, str(ROOT))
from quran_qari.acoustic.learner_data import decode_audio          # noqa: E402
from quran_qari.app.marking import split_of                        # noqa: E402
from quran_qari.data.dsp import normalise_rms                      # noqa: E402
from quran_qari.eval.adapters import convert                       # noqa: E402
from quran_qari.eval.detection_runner import _to_our_symbols       # noqa: E402
from quran_qari.eval.quranmb import parse_sequence                 # noqa: E402

APP = Path(r"C:/Users/msicu/Quran_Teacher_v2/mobile/www")
OUT = Path(__file__).with_name("app_method_results.json")
N = 64000
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "0" else None
INT8_ON = sys.argv[2] if len(sys.argv) > 2 else "cuda"

# ---- engine.js, ported line for line ---------------------------------------
CFG = dict(passRate=0.25, harakaDrop=2, maddLimit=1, strictVowel=True, strictLetter=True)


def edit_ops(a, b):
    n, m = len(a), len(b)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            dp[i, j] = dp[i - 1, j - 1] if ai == b[j - 1] else \
                1 + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and a[i - 1] == b[j - 1] and dp[i, j] == dp[i - 1, j - 1]:
            ops.append(("match", i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and j > 0 and dp[i, j] == dp[i - 1, j - 1] + 1:
            ops.append(("replace", i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and dp[i, j] == dp[i - 1, j] + 1:
            ops.append(("delete", i - 1, j)); i -= 1
        else:
            ops.append(("insert", i, j - 1)); j -= 1
    return ops[::-1]


class Engine:
    def __init__(self, harakat, madd):
        self.H, self.M = set(harakat), set(madd)

    def owners_of(self, spans, pos, ch):
        for i, (a, b) in enumerate(spans):
            if a <= pos < b:
                if pos == a and i > 0 and ch in self.H:
                    return [i - 1]
                return [i]
        return []

    def judge_owned(self, ref, owners, n_words, heard):
        """judge_selection for a verse whose sounds already carry their word
        (amk's side). Whole verse, edges exact as in the app's own data: no
        forgiveness at the head, madd length only at the tail."""
        track = [[w] for w in owners] + [[]]
        return self._verdicts(self.judge_span(list(ref), track, list(heard), False, "madd"),
                              0, n_words - 1)

    def judge_selection(self, phon, spans, heard, edges):
        w_from, w_to = 0, len(spans) - 1
        a, b = spans[w_from][0], spans[w_to][1]
        head = tail = ""
        head_exact = tail_exact = False
        he = edges[w_from] if edges else None
        te = edges[w_to] if edges else None
        na = a + (he[0] if he else 0)
        nb = b - (te[2] if te else 0)
        if na < nb:
            if he:
                a, head, head_exact = na, he[1], True
            if te:
                b, tail, tail_exact = nb, te[3], True
        if not head_exact and a < b and phon[a] in self.H:
            a += 1
        track = [[w_from] for _ in head]
        for pos in range(a, b):
            owners = []
            for w in self.owners_of(spans, pos, phon[pos]):
                w = min(max(w, w_from), w_to)
                if w not in owners:
                    owners.append(w)
            track.append(owners)
        track += [[w_to] for _ in tail]
        target = list(head) + list(phon[a:b]) + list(tail)
        track.append([])
        tally = self.judge_span(target, track, list(heard), not head_exact,
                                "madd" if tail_exact else "full")
        return self._verdicts(tally, w_from, w_to)

    def _verdicts(self, tally, w_from, w_to):
        bad = []
        for w in range(w_from, w_to + 1):
            t = tally.get(w)
            if not t or t["ok"] + t["bad"] == 0:
                bad.append(True)                 # "missing" fails the word
                continue
            rate = t["bad"] / (t["ok"] + t["bad"])
            vowel_bad = (CFG["strictVowel"] and t["vowel"]) or t["hdrop"] >= CFG["harakaDrop"]
            letter_bad = CFG["strictLetter"] and t["cons"]
            bad.append(rate > CFG["passRate"] or vowel_bad or letter_bad or t["madd"] >= CFG["maddLimit"])
        return bad

    def judge_span(self, target, track, heard, forgive_head, forgive_tail):
        H, M = self.H, self.M
        last = len(target) - 1
        tally = {}
        for op, ii, jj in edit_ops(target, heard):
            e = target[ii] if 0 <= ii < len(target) else ""
            g = heard[jj] if 0 <= jj < len(heard) else ""
            forgiven = False
            if op != "match":
                if forgive_head and op == "insert" and ii <= 0 and (g == "ء" or g in H):
                    forgiven = True
                elif forgive_tail and ii >= last:
                    forgiven = (e in M or g in M) if forgive_tail == "madd" else \
                        (e in H or e in M or g in H or g in M)
            for w in (track[ii] if 0 <= ii < len(track) else []):
                t = tally.setdefault(w, dict(ok=0, bad=0, vowel=False, madd=0, hdrop=0, cons=False))
                if op == "match" or forgiven:
                    t["ok"] += 1
                    continue
                t["bad"] += 1
                if op == "replace" and (e in H or g in H):
                    t["vowel"] = True
                if op == "replace" and e and g and e not in H and g not in H:
                    t["cons"] = True
                if op in ("delete", "insert") and (e in H or g in H):
                    t["hdrop"] += 1
                if op in ("delete", "insert") and (e in M or g in M):
                    t["madd"] += 1
        return tally


APP_ENGINE = Engine("ًٌٍَُِّْٰ", "اۦۥيو")
OUR_VOWELS = ["a", "i", "u", "aˤ", "iˤ", "uˤ"]
OUR_ENGINE = Engine(OUR_VOWELS, [v[0] + "ː" + v[1:] for v in OUR_VOWELS])


# ---- the two models, each decoding the way the app does ---------------------
def session(path, where):
    prov = ([("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})]
            if where == "cuda" else []) + ["CPUExecutionProvider"]
    return ort.InferenceSession(str(path), providers=prov)


def greedy(frames):
    out, prev = [], 0
    for best in frames.argmax(-1):
        if best == 0:
            prev = 0
            continue
        if best != prev:
            out.append(int(best))
        prev = best
    return out


MIC_THR, WIN, MARGIN = 0.006, 320, 1600       # index.html SET.micThr, trimSilence


def _loud(x):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64))) >= MIC_THR


def trim_silence(x):
    """index.html trimSilence: cut quiet 20 ms blocks off both ends, keep 0.1 s."""
    starts = range(0, len(x) - WIN + 1, WIN)
    start = next((i for i in starts if _loud(x[i:i + WIN])), 0)
    end = next((i + WIN for i in range(len(x) - WIN, -1, -WIN) if _loud(x[i:i + WIN])), len(x))
    start, end = max(0, start - MARGIN), min(len(x), end + MARGIN)
    return x[start:end] if end - start >= WIN else x


def has_speech(seg):
    return any(_loud(seg[i:i + WIN]) for i in range(0, len(seg) - WIN + 1, WIN))


def windows(raw, scaled=None):
    """index.html onSelection: silence trimmed, at most four 4-second windows,
    a window with no speech skipped. `scaled` (the same audio, rescaled) is
    what is cut when given; the speech test reads the raw level, as the app."""
    x = trim_silence(np.asarray(raw, dtype=np.float32))
    y = x if scaled is None else scaled(x)
    total = min(len(x), N * 4)
    return [y[s:min(s + N, total)] for s in range(0, total, N) if has_speech(x[s:min(s + N, total)])]


class Muaalem:
    name = "muaalem.onnx (in the app now)"

    def __init__(self):
        self.s = session(ROOT / "models" / "muaalem.onnx", "cuda")
        self.vocab = json.loads((APP / "phoneme_vocab.json").read_text(encoding="utf-8"))

    def heard(self, audio):
        out = []
        for w in windows(audio):
            x = np.zeros(N, dtype=np.float32)
            x[:len(w)] = w
            logits = self.s.run(["logits_phonemes"], {"audio": x})[0][0]
            vf = min(max(round(len(w) * logits.shape[0] / N), 1), logits.shape[0])
            out += [self.vocab[i] for i in greedy(logits[:vf])]
        return "".join(out)


class Amk:
    name = "amk_v18_int8 (yours)"

    def __init__(self):
        self.s = session(ROOT / "models" / "amk-qari-quran-v18-int8.onnx", INT8_ON)
        self.vocab = json.loads((ROOT / "models" / "amk-qari-quran-v18-int8.vocab.json")
                                .read_text(encoding="utf-8"))

    def heard(self, audio):
        out = []
        for w in windows(audio, scaled=normalise_rms):
            lp = self.s.run(["log_probs"], {"waveform": w[None, :].astype(np.float32)})[0][0]
            out += [self.vocab[i] for i in greedy(lp)]
        return out


# ---- the clips, the verse sounds, the word spans ----------------------------
def app_targets():
    by = {}
    pages = json.loads((APP / "quran_targets.json").read_text(encoding="utf-8"))["pages"]
    for key, page in pages.items():
        s = int(key.split(":")[0])
        for ay in page["ayat"]:
            by[(s, ay["aya"])] = ay
    return by


def our_owners(tgt, ref):
    """The word each of OUR verse sounds belongs to, taken from the app's own
    word spans: each word's slice of the app's verse is converted to our
    symbols (the adapter the Benchmark uses), the converted verse lined up
    with ours, and each of our sounds takes its partner's word. A short
    vowel opening a slice is the previous word's ending (engine.js
    ownersOf)."""
    conv, own = [], []
    for w, (a, b) in enumerate(tgt["spans"]):
        for k, sym in enumerate(convert(list(tgt["phonemes"][a:b]), "muaalem").symbols):
            conv.append(sym)
            own.append(w - 1 if (k == 0 and w > 0 and sym in OUR_VOWELS) else w)
    out = [None] * len(ref)
    for op, i, j in edit_ops(list(ref), conv):
        if op in ("match", "replace"):
            out[i] = own[j]
    last = 0
    for i, w in enumerate(out):              # a sound with no partner: its neighbour's word
        out[i] = last if w is None else w
        last = out[i]
    return out


def clips():
    latest = {}
    for line in (ROOT / "data" / "verified_positions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            latest[r["id"]] = r
    return [r for r in latest.values()
            if not (r.get("skip") or "").strip() and split_of(str(r["id"])) == "test"]


def main():
    targets = app_targets()
    recs = clips()[:LIMIT] if LIMIT else clips()
    models = [Muaalem(), Amk()]
    stats = {m.name: dict(tp=0, fp=0, fn=0, words=0, clean=0, clean_pass=0, wrong=0, wrong_caught=0,
                          seconds=0.0) for m in models}
    skipped = {}
    t0 = time.time()
    for k, r in enumerate(recs, 1):
        meta = json.loads((ROOT / "data/learners/app_mic" / f"{r['id']}.json").read_text(encoding="utf-8"))
        s, a = int(meta["surah"]), int(meta["ayah"])
        row = pq.read_table(str(ROOT / "data/learners/app_mic" / f"{r['id']}.parquet")).to_pylist()[0]
        ref = _to_our_symbols(parse_sequence(str(row.get("phoneme_ref") or "")))
        if list(r.get("ref") or []) != ref:
            skipped["reference changed"] = skipped.get("reference changed", 0) + 1
            continue
        tgt = targets.get((s, a))
        if tgt is None:
            skipped["verse not in the app"] = skipped.get("verse not in the app", 0) + 1
            continue
        owners = our_owners(tgt, ref)
        audio = decode_audio((row.get("audio") or {}).get("bytes") or row.get("bytes"))
        flags = r["flags"]
        truth = [False] * len(tgt["spans"])
        for pos, f in enumerate(flags):
            if f:
                truth[owners[pos]] = True
        wrong = any(flags)
        for m in models:
            t = time.time()
            heard = m.heard(audio)
            st = stats[m.name]
            st["seconds"] += time.time() - t
            bad = (APP_ENGINE.judge_selection(tgt["phonemes"], tgt["spans"], heard, tgt.get("edges"))
                   if isinstance(m, Muaalem) else
                   OUR_ENGINE.judge_owned(ref, owners, len(tgt["spans"]), heard))
            st["words"] += len(bad)
            st["tp"] += sum(b and t_ for b, t_ in zip(bad, truth))
            st["fp"] += sum(b and not t_ for b, t_ in zip(bad, truth))
            st["fn"] += sum(t_ and not b for b, t_ in zip(bad, truth))
            if wrong:
                st["wrong"] += 1
                st["wrong_caught"] += any(b and t_ for b, t_ in zip(bad, truth))
            else:
                st["clean"] += 1
                st["clean_pass"] += not any(bad)
        if k % 25 == 0 or k == len(recs):
            print(f"{k}/{len(recs)} clips  {time.time() - t0:.0f}s", flush=True)
    out = {"clips": len(recs), "skipped": skipped, "models": {}}
    for name, st in stats.items():
        p = st["tp"] / max(st["tp"] + st["fp"], 1)
        rc = st["tp"] / max(st["tp"] + st["fn"], 1)
        out["models"][name] = dict(
            st, precision=p, recall=rc, f1=2 * p * rc / max(p + rc, 1e-9),
            clean_pass_rate=st["clean_pass"] / max(st["clean"], 1),
            wrong_caught_rate=st["wrong_caught"] / max(st["wrong"], 1),
            sec_per_clip=st["seconds"] / max(st["clean"] + st["wrong"], 1))
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
