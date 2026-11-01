"""Step 2 of porting the scorer (31 Oct): what the Python scorer reads and
what it gives back, on exam clips, for scorer.js to reproduce.

    python parity_export.py [limit]
        -> parity_lp.bin     the model's log-probs, float32, clips back to back
           parity.json       per clip: frames, verse as read, madd grades, and
                             the Python answers (gop, gop_raw, frames, write,
                             spans, the 27 judge clues); plus the norms and
                             each sound's deletion cost
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, r"C:/Users/msicu/quran-qari")
import onnxruntime                                                  # noqa: E402

onnxruntime.get_available_providers = lambda: ["CPUExecutionProvider"]
from quran_qari.app import jobs                                    # noqa: E402
from quran_qari.decoder.constrained import SYMBOLS                 # noqa: E402
from quran_qari.decoder.deviation import DeviationCosts           # noqa: E402
from quran_qari.eval import detection_runner as dr                 # noqa: E402
from quran_qari.eval import duration, judge                        # noqa: E402


class Capture:
    """The model, keeping its last output."""

    def __init__(self, inner):
        self.inner = inner
        self.last = None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, wave, *a, **k):
        out = self.inner(wave, *a, **k)
        self.last = out["log_probs"][0].float().cpu().numpy()
        return out


def main(limit):
    job = jobs.Job(kind="check", label="scorer parity")
    model, _ = jobs._verified_model({"foreign": "amk-qari-quran-v18-int8.onnx"}, job)
    cap = Capture(model)
    seen, clips = {}, []
    lp_file = open(HERE / "parity_lp.bin", "wb")

    real_apply = duration.apply

    def apply(gop, reference, n_frames, norms, grades=None):
        seen["grades"] = None if grades is None else list(grades)
        return real_apply(gop, reference, n_frames, norms, grades)

    duration.apply = apply
    real_lc = dr.letter_clues

    def letter_clues(model_, wave, read_raw, **kw):
        seen.clear()
        res = real_lc(model_, wave, read_raw, **kw)
        if res is None:
            return res
        lp = np.ascontiguousarray(cap.last, dtype=np.float32)
        lp_file.write(lp.tobytes())
        sym = [str(s) for s in res["sym"]]
        write = [bool(x) for x in res["write"]]
        clue = {"gop": res["gop"], "gop_raw": res["gop_raw"], "frames": res["frames"],
                "sym": sym, "write": write, "grade": seen.get("grades")}
        clips.append({
            "T": int(lp.shape[0]), "C": int(lp.shape[1]), "ref": sym,
            "grades": seen.get("grades"), "temperature": kw.get("temperature"),
            "gop": [float(x) for x in res["gop"]], "gop_raw": [float(x) for x in res["gop_raw"]],
            "frames": [int(x) for x in res["frames"]], "write": write,
            "spans": [list(s) for s in res["spans"]],
            "features": judge.features(clue).tolist(),
        })
        return res

    dr.letter_clues = letter_clues
    dr.run_verified(cap, split="test", limit=limit, keep_scores=True, write_down=True,
                    on_progress=lambda d, t: print(f"{d}/{t}", flush=True))
    lp_file.close()
    costs = DeviationCosts()
    (HERE / "parity.json").write_text(json.dumps({
        "symbols": ["<blank>", *SYMBOLS],
        "delete_cost": {s: costs.delete(s) for s in SYMBOLS},
        "norms": duration.load_norms(),
        "clips": clips,
    }, ensure_ascii=False), encoding="utf-8")
    print(f"parity.json: {len(clips)} clips, "
          f"{sum(c['T'] for c in clips)} frames", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 120)
