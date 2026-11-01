"""Step 4 (31 Oct): exam clips for the S10 test -- the audio exactly as the
laptop fed amk_v18_int8 (normalised, whole clip), and the laptop's raw model
output for it (onnxruntime CPU), to set beside the phone's.

    python export_phone_clips.py [how many]
        -> phone_clips.json (per clip: its place in parity.json, id, verse,
           samples, frames), phone_waves.bin and phone_raw_laptop.bin (float32)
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
from quran_qari.data.dsp import normalise_rms                       # noqa: E402
from quran_qari.eval import judge                                  # noqa: E402


def main(k):
    d = json.loads((HERE / "parity.json").read_text(encoding="utf-8"))["clips"]
    per = pickle.loads((HERE / "scorer_base_test.pkl").read_bytes())["per_clip"]
    v = json.loads((HERE / "verse_sounds.json").read_text(encoding="utf-8"))
    dec = dict(zip(v["alphabet"], v["symbols"]))
    straight = []
    for i, (p, c) in enumerate(zip(per, d)):
        vs = judge.verse_of(p["id"])
        key = f"{int(vs[:3])}:{int(vs[3:])}"
        if [dec[ch] for ch in v["verses"][key][0]] == c["ref"]:
            straight.append((c["T"], i, p["id"], [int(vs[:3]), int(vs[3:])], any(p["human"])))
    straight.sort()
    pick = [straight[round(j * (len(straight) - 1) / (k - 1))] for j in range(k)]
    sess = ort.InferenceSession(str(ROOT / "models" / "amk-qari-quran-v18-int8.onnx"),
                                providers=["CPUExecutionProvider"])
    clips = []
    with open(HERE / "phone_waves.bin", "wb") as fw, open(HERE / "phone_raw_laptop.bin", "wb") as fr:
        for T, i, cid, verse, wrong in pick:
            row = pq.read_table(str(ROOT / "data" / "learners" / "app_mic" / f"{cid}.parquet")).to_pylist()[0]
            payload = row.get("bytes") or (row.get("audio") or {}).get("bytes")
            wave = normalise_rms(np.asarray(decode_audio(payload), dtype=np.float32)).astype(np.float32)
            raw = sess.run(None, {"waveform": wave[None, :]})[0][0].astype(np.float32)
            assert raw.shape[0] == T, (cid, raw.shape, T)
            fw.write(wave.tobytes())
            fr.write(np.ascontiguousarray(raw).tobytes())
            clips.append({"i": i, "id": cid, "verse": verse, "samples": int(len(wave)),
                          "frames": int(raw.shape[0]), "classes": int(raw.shape[1]), "marked": wrong})
    (HERE / "phone_clips.json").write_text(json.dumps(clips), encoding="utf-8")
    secs = [c["samples"] / 16000 for c in clips]
    print(f"{len(clips)} clips, {min(secs):.1f}-{max(secs):.1f} s, "
          f"{sum(c['marked'] for c in clips)} with marks", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
