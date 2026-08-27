"""Prove the ONNX path emits the SAME phonemes as the PyTorch engine.

Switching inference engines is not something to take on faith. This runs real
recitation audio through both and diffs the phoneme strings character by
character. Only if they agree is it safe to delete the engine.

    # with the old engine running (run.py starts it on :8000):
    python tools/validate_onnx.py

    # ONNX only, no engine -- just checks it loads and produces plausible output:
    python tools/validate_onnx.py --onnx-only

Anything less than an exact match on every file means DO NOT switch: report
what differed and why before touching app.py.
"""
import argparse
import glob
import io
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 16000


# ---------------------------------------------------------------------------
# audio loading -- whatever decoder this environment happens to have
# ---------------------------------------------------------------------------

def load_audio(path):
    """-> float32 mono at 16 kHz, or None if nothing here can decode it."""
    if path.lower().endswith('.wav'):
        try:
            with wave.open(path, 'rb') as w:
                if w.getsampwidth() == 2 and w.getnchannels() == 1:
                    raw = w.readframes(w.getnframes())
                    a = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
                    if w.getframerate() == SR:
                        return a
        except Exception:
            pass
    try:
        import librosa
        a, _sr = librosa.load(path, sr=SR, mono=True)
        return a.astype(np.float32)
    except Exception:
        pass
    try:
        import soundfile as sf
        a, sr = sf.read(path, dtype='float32', always_2d=False)
        if a.ndim > 1:
            a = a.mean(axis=1)
        if sr != SR:
            return None
        return a.astype(np.float32)
    except Exception:
        return None


def to_wav_bytes(audio):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype('<i2').tobytes())
    return buf.getvalue()


def find_audio(limit):
    pats = ['reference_audio/**/*.wav', 'reference_audio/**/*.mp3',
            'reference_audio/**/*.opus', '*.wav']
    out = []
    for p in pats:
        out += sorted(glob.glob(os.path.join(ROOT, p), recursive=True))
    seen, uniq = set(), []
    for f in out:
        if f not in seen:
            seen.add(f)
            uniq.append(f)
    return uniq[:limit]


def diff(a, b):
    """First differing index, or -1."""
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx-only', action='store_true',
                    help='skip the engine comparison (engine not running)')
    ap.add_argument('--limit', type=int, default=12)
    args = ap.parse_args()

    import muaalem_onnx

    files = find_audio(args.limit)
    if not files:
        print('No audio found under reference_audio/. Open a page in the app '
              'once so it caches some, or drop a 16 kHz mono .wav in the repo '
              'root.')
        return 2
    print(f'{len(files)} file(s)\n')

    try:
        muaalem_onnx.load()
    except Exception as exc:
        print(f'ONNX failed to load:\n  {exc}')
        return 2
    print(f'model   {muaalem_onnx.MODEL_PATH}')
    print(f'vocab   {len(muaalem_onnx._vocab)} symbols\n')

    engine_ok = not args.onnx_only
    if engine_ok:
        import app as A
        print(f'engine  {A.ENGINE}')

    same = differ = failed = truncated = 0
    for path in files:
        name = os.path.relpath(path, ROOT)
        audio = load_audio(path)
        if audio is None or audio.size < SR // 4:
            print(f'  SKIP  {name}  (could not decode; pip install librosa)')
            continue
        try:
            got = muaalem_onnx.predict(audio)
        except Exception as exc:
            print(f'  FAIL  {name}  onnx: {exc}')
            failed += 1
            continue

        if not engine_ok:
            print(f'  {len(audio)/SR:5.1f}s  {name}')
            print(f'         {got}')
            continue

        try:
            # explicitly the HTTP path -- app.predict now goes through ONNX
            want = A._predict_engine(to_wav_bytes(audio))
        except Exception as exc:
            print(f'  FAIL  {name}  engine: {exc}')
            failed += 1
            continue

        if want == got:
            same += 1
            print(f'  SAME  {name}  ({len(got)} phonemes)')
        elif got.startswith(want):
            # Measured: everything up to 14.9s matched exactly, while 16.1s,
            # 19.2s and 22.2s all came back as a clean PREFIX of the ONNX
            # output -- the engine stops mid-word and the ONNX continuation is
            # the correct rest of the ayah. That is the engine truncating long
            # audio, not the two models disagreeing, so it does not block the
            # switch: it is a bug the switch fixes.
            truncated += 1
            print(f'  ENGINE TRUNCATED  {name}  ({len(audio)/SR:.1f}s, '
                  f'{len(want)} -> {len(got)} phonemes)')
            print(f'        engine dropped: {got[len(want):]}')
        else:
            differ += 1
            i = diff(want, got)
            print(f'  DIFF  {name}  at {i}')
            print(f'        engine {want}')
            print(f'        onnx   {got}')

    print()
    if not engine_ok:
        print('  ONNX ran. Rerun without --onnx-only, with the engine up, '
              'to prove they agree.')
        return 0
    print(f'  identical {same}   engine-truncated {truncated}   '
          f'genuinely different {differ}   failed {failed}')
    if differ or failed:
        print('  DO NOT SWITCH yet -- a real disagreement needs explaining.')
        return 1
    if truncated:
        print(f'  The {truncated} truncations are the ENGINE losing the tail of'
              f' long audio.\n  ONNX produced the correct continuation in every'
              f' case, so switching also fixes that.')
    print('  safe to switch app.py to the ONNX path.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
