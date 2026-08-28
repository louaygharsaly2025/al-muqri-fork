"""In-process muaalem inference: audio -> Quran Phonetic Script.

Replaces the quran-muaalem-engine HTTP server. That server needed PyTorch and
LitServe (a multi-GB install), downloaded its weights from HuggingFace on first
run, and had to be spawned on port 8000 before the app could start. This module
needs onnxruntime and numpy, loads a local file, and runs in-process.

WHAT IT DOES
------------
1. Filterbank features, in numpy. The model wants SeamlessM4T-style log-mel
   features, 80 mels, stacked in pairs to 160. The exact recipe is lifted from
   tools/foldexport_4s.py, where it was folded into the Android graph and
   verified against the HuggingFace extractor to ~7e-5. Reimplementing it here
   is what lets the app drop `transformers`.
2. One ONNX session run, dynamic length -- no 4-second window, so no chunking
   and no seam artefacts on long phrases. That is the whole reason the desktop
   export is shaped differently from the phone's.
3. CTC decode, mirroring engine.js decodePhonemes exactly: argmax per frame,
   collapse repeats, drop blank 0, map ids through the vocabulary.

The model is fp32: same weights and same arithmetic as the PyTorch engine, so
the phonemes it emits are the same. tools/validate_onnx.py is what proves that
rather than assuming it.
"""
import json
import os
import sys
import threading

import numpy as np

# When packaged with PyInstaller the model and its tables sit NEXT TO the .exe,
# not inside the frozen bundle -- build_exe.bat copies them there. app.py makes
# the same distinction for its own data files.
if getattr(sys, 'frozen', False):
    APP_DIR = os.path.dirname(sys.executable)
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.getenv('MUAALEM_ONNX', os.path.join(APP_DIR, 'muaalem.fp32.onnx'))
FBANK_PATH = os.getenv('MUAALEM_FBANK', os.path.join(APP_DIR, 'muaalem_fbank.npz'))


def _find_vocab():
    env = os.getenv('MUAALEM_VOCAB')
    if env:
        return env
    for p in (os.path.join(APP_DIR, 'mobile', 'www', 'phoneme_vocab.json'),
              os.path.join(APP_DIR, 'phoneme_vocab.json')):
        if os.path.exists(p):
            return p
    return os.path.join(APP_DIR, 'mobile', 'www', 'phoneme_vocab.json')


VOCAB_PATH = _find_vocab()

SAMPLE_RATE = 16000
FRAME = 400          # 25 ms
HOP = 160            # 10 ms
NFFT = 512
MEL_FLOOR = 1.192092955078125e-07

_lock = threading.Lock()
_sess = None
_out_names = None
_win = None
_mel = None
_cosm = None
_sinm = None
_vocab = None


def _dft_tables():
    """Real DFT as a matmul, the same way the Android graph folds it."""
    n = np.arange(NFFT)[:, None]
    k = np.arange(NFFT // 2 + 1)[None, :]
    ang = 2 * np.pi * n * k / NFFT
    return (np.cos(ang).astype(np.float32), (-np.sin(ang)).astype(np.float32))


# Progress of the first-run model download, readable by the UI. The download
# happens inside load(), which the web layer calls from a request thread, so
# the browser needs somewhere to poll rather than a blocked response.
DOWNLOAD = {'active': False, 'done': 0, 'total': 0, 'phase': '', 'error': ''}


def _download_progress(done, total, phase):
    DOWNLOAD['active'] = done < total
    DOWNLOAD['done'] = done
    DOWNLOAD['total'] = total
    DOWNLOAD['phase'] = phase


def download_state():
    """Snapshot for /health so the UI can show a progress bar."""
    d = dict(DOWNLOAD)
    d['pct'] = (100.0 * d['done'] / d['total']) if d['total'] else 0.0
    return d


def load():
    """Build the session once. Safe to call from several threads."""
    global _sess, _out_names, _win, _mel, _cosm, _sinm, _vocab
    if _sess is not None:
        return
    with _lock:
        if _sess is not None:
            return
        import onnxruntime as ort

        # The weights are not shipped with the app -- they are 2.4 GB, which is
        # more than a user should download before deciding they want this, and
        # more than a GitHub release asset can hold. Fetch them once, here, on
        # the first launch that actually needs to listen to anything. Every
        # launch after this is offline again.
        # The model is TWO files: the graph and its 2.4 GB weights sidecar.
        # Asking only "does the graph exist?" was wrong -- an interrupted first
        # run leaves the small graph in place and the weights half-written, and
        # ONNX then dies with "External data path does not exist". Ask
        # model_fetch, which checks every file and its size.
        try:
            import model_fetch
        except Exception:
            model_fetch = None
        if model_fetch is not None and model_fetch.missing(APP_DIR):
            model_fetch.ensure(APP_DIR, _download_progress)
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError(
                f"model not found: {MODEL_PATH}\n"
                f"Download it with:  python model_fetch.py\n"
                f"or build it with:  python tools/export_fp32_dynamic.py")
        if not os.path.exists(FBANK_PATH):
            raise RuntimeError(
                f"filterbank tables not found: {FBANK_PATH}\n"
                f"They are written by tools/export_fp32_dynamic.py")

        tabs = np.load(FBANK_PATH)
        _win = tabs['window'].astype(np.float32)
        _mel = tabs['mel_filters'].astype(np.float32)
        _cosm, _sinm = _dft_tables()

        with open(VOCAB_PATH, encoding='utf-8') as f:
            raw = json.load(f)
        # id -> symbol, however the file happens to be keyed
        if isinstance(raw, dict):
            _vocab = {int(k): v for k, v in raw.items()}
        else:
            _vocab = {i: s for i, s in enumerate(raw)}

        so = ort.SessionOptions()
        so.graph_optimization_level = \
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Measured on an 8-core desktop: ORT's own default beat every explicit
        # setting (1.44s for a 4s phrase, against 1.65s at 4 threads and 1.72s
        # at 8). Forcing intra_op threads makes this model SLOWER, so the knob
        # stays available but unset.
        n_threads = int(os.getenv('ORT_THREADS', '0'))
        if n_threads > 0:
            so.intra_op_num_threads = n_threads
        _sess = ort.InferenceSession(MODEL_PATH, sess_options=so,
                                     providers=['CPUExecutionProvider'])
        _out_names = [o.name for o in _sess.get_outputs()]


def features(audio):
    """log-mel features for float32 audio in -1..1, shaped [1, T//2, 160].

    Mirrors tools/foldexport_4s.py Full.forward step for step, so the desktop
    and the phone feed their models the same numbers.
    """
    x = np.asarray(audio, dtype=np.float32) * 32768.0
    if x.shape[0] < FRAME:
        x = np.pad(x, (0, FRAME - x.shape[0]))

    n_frames = 1 + (x.shape[0] - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n_frames)[:, None]
    fr = x[idx]                                        # [F, 400]
    fr = fr - fr.mean(axis=1, keepdims=True)
    pre = np.concatenate([fr[:, :1] * 0.03,
                          fr[:, 1:] - 0.97 * fr[:, :-1]], axis=1)
    w = pre * _win
    w = np.pad(w, ((0, 0), (0, NFFT - FRAME)))
    re = w @ _cosm
    im = w @ _sinm
    power = re * re + im * im
    mspec = power @ _mel                               # [F, 80]
    lm = np.log(np.clip(mspec, MEL_FLOOR, None))
    lm = (lm - lm.mean(0)) / np.sqrt(lm.var(0, ddof=1) + 1e-7)
    if lm.shape[0] % 2:
        lm = np.pad(lm, ((0, 1), (0, 0)))
    feats = lm.reshape(1, lm.shape[0] // 2, 160).astype(np.float32)
    return feats


def decode_phonemes(logits):
    """CTC greedy decode. Mirrors engine.js decodePhonemes exactly."""
    ids = logits.argmax(axis=-1)
    out = []
    prev = 0
    for i in ids:
        i = int(i)
        if i == 0:              # blank
            prev = 0
            continue
        if i == prev:           # collapse consecutive
            continue
        out.append(_vocab.get(i, ''))
        prev = i
    return ''.join(out)


def predict(audio):
    """float32 audio at 16 kHz -> phoneme string."""
    load()
    feats = features(audio)
    am = np.ones((1, feats.shape[1]), dtype=np.int64)
    res = _sess.run(None, {'input_features': feats, 'attention_mask': am})
    if 'logits_phonemes' in _out_names:
        logits = res[_out_names.index('logits_phonemes')]
    else:
        logits = res[0]
    return decode_phonemes(logits[0])


def ready():
    return _sess is not None
