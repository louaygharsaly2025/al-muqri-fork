"""Step 1 of porting the scorer to Al-Muqri (31 Oct): does the scorer keep its
numbers when amk_v18_int8 hears the audio the way a phone would?

    base     the Benchmark's way: the whole clip, as stored
    trim     the app's silence trim (index.html trimSilence), then the whole
             phrase in one pass (the model takes any length)
    windows  trimmed, then 4-second windows, each heard on its own and the
             pieces joined (if the phone must keep the app's fixed windows)

No 16-second cap: 106 of the 475 exam clips run longer after trimming, and
the cap would cut their endings off.

    python scorer_app_audio.py <base|trim|windows> <train|test> [limit]
        -> scorer_<cond>_<split>.pkl (per-clip clues, as the Benchmark keeps)
    python scorer_app_audio.py score
        -> letter weights learned once on base/train (the judge a phone would
           ship), each condition's exam scored with them
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, r"C:/Users/msicu/quran-qari")
sys.path.insert(0, str(HERE))
_argv, sys.argv = sys.argv, sys.argv[:1]       # app_method_test reads argv on import
import app_method_test as T                                        # noqa: E402
sys.argv = _argv
from quran_qari.app import jobs                                   # noqa: E402
from quran_qari.data import dsp                                    # noqa: E402
from quran_qari.eval import judge                                  # noqa: E402
from quran_qari.eval.detection_runner import run_verified          # noqa: E402

N = 64000


class Windowed:
    """The model heard in 4-second windows, the pieces' frames joined. A last
    sliver under 0.1 s rides with the window before it."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, wave, lengths=None):
        n = wave.shape[-1]
        cuts = list(range(0, n, N)) + [n]
        if len(cuts) > 2 and cuts[-1] - cuts[-2] < 1600:
            del cuts[-2]
        parts = [self.inner(wave[..., a:b])["log_probs"] for a, b in zip(cuts, cuts[1:])]
        lp = torch.cat(parts, dim=1)
        return {"log_probs": lp, "lengths": torch.tensor([lp.shape[1]], dtype=torch.long)}


def decode(cond, split, limit):
    import os
    if os.environ.get("SCORER_CPU"):
        import onnxruntime
        onnxruntime.get_available_providers = lambda: ["CPUExecutionProvider"]
    job = jobs.Job(kind="check", label="scorer on app-style audio")
    model, _ = jobs._verified_model({"foreign": "amk-qari-quran-v18-int8.onnx"}, job)
    print("providers:", model.session.get_providers(), flush=True)
    if cond in ("trim", "windows"):
        real = dsp.normalise_rms
        dsp.normalise_rms = lambda x, *a, **k: real(T.trim_silence(np.asarray(x, np.float32)), *a, **k)
    if cond == "windows":
        model = Windowed(model)
    t0 = time.time()

    def prog(done, total):
        if done % 50 == 0 or done == total:
            print(f"{cond}/{split} {done}/{total}  {time.time() - t0:.0f}s", flush=True)

    res = run_verified(model, thresholds=(-6.0,), split=split, limit=limit, keep_scores=True,
                       write_down=True, on_progress=prog)
    per = res.get("per_clip") or []
    out = HERE / f"scorer_{cond}_{split}.pkl"
    out.write_bytes(pickle.dumps({"per_clip": per, "position_auc": res.get("position_auc"),
                                  "clips": res.get("clips"), "seconds": time.time() - t0}))
    print(f"{out.name}: {len(per)} clips, GOP position AUC {res.get('position_auc')}, "
          f"{(time.time() - t0) / max(len(per), 1):.2f} s/clip", flush=True)


def score():
    train = pickle.loads((HERE / "scorer_base_train.pkl").read_bytes())["per_clip"]
    k75 = list(judge.TARGETS).index(0.75)
    print(f"letter weights learned on {len(train)} training-side clips "
          f"({sum(1 for c in train if any(c['human']))} with mistakes)")
    for cond in ("base", "trim", "windows"):
        p = HERE / f"scorer_{cond}_test.pkl"
        if not p.exists():
            continue
        d = pickle.loads(p.read_bytes())
        _, jr = judge.train_and_score(train, d["per_clip"])
        w, c = jr["weights"], jr["weights"]["cards"][k75]
        print(f"{cond:8s} clips {len(d['per_clip'])}  position AUC {w['position_auc']:.3f}  "
              f"clip AUC {w['clip_auc']:.3f}  precision {c['precision']:.1%}  recall {c['recall']:.1%}  "
              f"F1 {c['f1']:.3f}  clean passed {c['clean_pass_rate']:.1%}  "
              f"({d['seconds'] / max(len(d['per_clip']), 1):.2f} s/clip)")


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score()
    else:
        decode(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
