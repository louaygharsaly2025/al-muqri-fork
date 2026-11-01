"""Working WHILE the reciter recites (31 Oct): does levelling the audio as it
arrives keep the scorer's marks?

The exam clips (same order as parity.json) are cut the way Al-Muqri's live
mode cuts a recitation (index.html start(): 85 ms blocks, speech above
0.006 RMS, a 0.5 s silence ends a phrase, a partial at each word gap once
1.6 s of new audio has come, a forced cut at 13 s) and run through
amk_v18_int8 two ways:

    phrase   what the S10 does now: each finished phrase levelled as a whole
             (normalise_rms), cut in two from 2.5 s at its quietest moment
    stream   each partial's NEW audio is run as soon as it comes (1 s or
             more), levelled by the phrase's loudness SO FAR; at the phrase's
             end only the rest is run

    python stream_emulate.py [limit]
        -> stream_<way>.bin (raw model output, clips back to back) and
           stream_<way>.json (frames per clip, model runs, audio per run)
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = Path(r"C:/Users/msicu/quran-qari")
sys.path.insert(0, str(ROOT))
import onnxruntime as ort                                           # noqa: E402
import pyarrow.parquet as pq                                        # noqa: E402

from quran_qari.acoustic.learner_data import decode_audio           # noqa: E402

SR = 16000
BLOCK = 1365                     # 4096 samples at 48 kHz
SIL_RMS, SIL_HOLD_MS, MIN_PHRASE_S, MAX_PHRASE_S, PRE_ROLL_S = 0.006, 500, 1.6, 13.0, 0.25
SCORER_MIN_S = 0.4
TARGET = 10 ** (-23 / 20)


def level(x, ref=None):
    """normalise_rms, the gain taken from `ref` (default: x itself)."""
    r = x if ref is None else ref
    rms = float(np.sqrt(np.mean(np.square(r.astype(np.float64))))) if len(r) else 0.0
    if rms <= 0:
        return x.astype(np.float32)
    return np.clip(x * (TARGET / rms), -1, 1).astype(np.float32)


def live_cuts(audio):
    """The live recorder's events: ('partial', phrase so far) and ('final', phrase)."""
    events, phrase, preroll = [], [], []
    speaking, silent_for, sent_up_to = False, 0.0, 0
    block_ms = BLOCK / SR * 1000

    def flush():
        nonlocal phrase, preroll, speaking, silent_for, sent_up_to
        tot = sum(len(b) for b in phrase)
        if tot >= SR * SCORER_MIN_S:
            events.append(("final", np.concatenate(phrase)))
        phrase, preroll, speaking, silent_for, sent_up_to = [], [], False, 0.0, 0

    for s in range(0, len(audio), BLOCK):
        d = audio[s:s + BLOCK]
        rms = float(np.sqrt(np.mean(np.square(d)))) if len(d) else 0.0
        if rms >= SIL_RMS:
            if not speaking:
                speaking, phrase, preroll = True, list(preroll), []
            silent_for = 0.0
            phrase.append(d)
        elif speaking:
            silent_for += block_ms
            phrase.append(d)
            if silent_for >= SIL_HOLD_MS:
                flush()
                continue
        else:
            preroll.append(d)
            while sum(len(b) for b in preroll) > SR * PRE_ROLL_S and len(preroll) > 1:
                preroll.pop(0)
        if speaking:
            tot = sum(len(b) for b in phrase)
            grown = tot - sent_up_to
            if grown >= SR * MIN_PHRASE_S and ((0 < silent_for < SIL_HOLD_MS) or grown >= SR * 4):
                sent_up_to = tot
                events.append(("partial", np.concatenate(phrase)))
            if tot > SR * MAX_PHRASE_S:
                flush()
    if phrase:
        flush()
    return events


def split_quiet(x, n_min):
    """phraseLogProbs' windows: at most 4 s, two from 2.5 s, cut at the
    quietest moment near each even split."""
    n = max(2 if len(x) >= 40000 else 1, -(-len(x) // 64000))
    cuts = [0]
    for i in range(1, n):
        aim = round(i * len(x) / n)
        lo, hi = max(cuts[-1] + 8000, aim - 8000), min(len(x) - 8000, aim + 8000)
        best, best_e = aim, np.inf
        for p in range(lo, hi - 320 + 1, 160):
            e = float(np.sum(np.square(x[p:p + 320])))
            if e < best_e:
                best_e, best = e, p + 160
        cuts.append(best)
    cuts.append(len(x))
    return [x[a:b] for a, b in zip(cuts, cuts[1:])]


def main(limit):
    per = pickle.loads((HERE / "scorer_base_test.pkl").read_bytes())["per_clip"]
    if limit:
        per = per[:limit]
    sess = ort.InferenceSession(str(ROOT / "models" / "amk-qari-quran-v18-int8.onnx"),
                                providers=["CPUExecutionProvider"])
    run = lambda w: sess.run(None, {"waveform": w[None, :]})[0][0].astype(np.float32)  # noqa: E731
    out = {k: {"bin": open(HERE / f"stream_{k}.bin", "wb"), "frames": [], "runs": [], "secs": []}
           for k in ("phrase", "stream")}
    for n, p in enumerate(per):
        row = pq.read_table(str(ROOT / "data" / "learners" / "app_mic" / f"{p['id']}.parquet")).to_pylist()[0]
        audio = np.asarray(decode_audio(row.get("bytes") or (row.get("audio") or {}).get("bytes")), np.float32)
        events = live_cuts(audio)
        parts = {"phrase": [], "stream": []}
        runs = {"phrase": 0, "stream": 0}
        done = 0                                   # stream: phrase samples already run
        for kind, x in events:
            if kind == "partial":
                if len(x) - done >= SR:            # 1 s or more of new audio
                    parts["stream"].append(run(level(x[done:], ref=x)))
                    runs["stream"] += 1
                    done = len(x)
                continue
            if len(x) - done >= 1600:              # a rest under 0.1 s is left out
                parts["stream"].append(run(level(x[done:], ref=x) if done else level(x)))
                runs["stream"] += 1
            done = 0
            for w in split_quiet(level(x), 2):
                parts["phrase"].append(run(w))
                runs["phrase"] += 1
        for k in out:
            lp = np.concatenate(parts[k]) if parts[k] else np.zeros((0, 44), np.float32)
            out[k]["bin"].write(np.ascontiguousarray(lp).tobytes())
            out[k]["frames"].append(int(lp.shape[0]))
            out[k]["runs"].append(runs[k])
        if (n + 1) % 25 == 0:
            print(f"{n + 1}/{len(per)}", flush=True)
    for k, o in out.items():
        o["bin"].close()
        (HERE / f"stream_{k}.json").write_text(json.dumps({"frames": o["frames"], "runs": o["runs"]}))
    print("done", {k: sum(o["runs"]) for k, o in out.items()}, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
