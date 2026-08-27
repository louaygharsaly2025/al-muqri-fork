"""Export the muaalem model to fp32 ONNX with a DYNAMIC time axis, for Windows.

WHY THIS SHAPE OF EXPORT
------------------------
Android ships a raw-audio model frozen at 4 seconds (tools/foldexport_4s.py),
because folding the feature extraction into the graph needs `unfold`, which the
legacy exporter cannot make dynamic. That fixed window is why the phone chunks
long phrases and stitches them back together.

The desktop has no such constraint, so it takes the other half of the deal:
export FEATURES -> LOGITS with dynamic axes (which already works, see
export_onnx.py), and compute the filterbank in numpy at runtime. The fbank math
is small, exactly documented in foldexport_4s.py, and verified there against the
HF extractor to ~7e-5.

The payoff is that the shipped app needs onnxruntime and numpy -- no torch, no
transformers, no litserve, and no first-run download from HuggingFace.

WHAT IT WRITES
--------------
    muaalem.fp32.onnx        (+ .onnx.data for the weights)
    muaalem_fbank.npz        window[400] and mel_filters[257,80], lifted out of
                             the HF feature extractor so runtime never imports it

Run this ONCE, in the environment that already has torch + quran-muaalem:

    conda activate quran_teacher
    python tools/export_fp32_dynamic.py
"""
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoFeatureExtractor
from quran_muaalem.modeling.modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.getenv('MUAALEM_HF', 'obadx/muaalem-model-v3_2')
OUT = os.path.join(ROOT, 'muaalem.fp32.onnx')
FBANK = os.path.join(ROOT, 'muaalem_fbank.npz')


def main():
    print('loading feature extractor + model (may take a minute)...', flush=True)
    fe = AutoFeatureExtractor.from_pretrained(MODEL)
    model = Wav2Vec2BertForMultilevelCTC.from_pretrained(MODEL).eval()

    # The two tables the numpy extractor needs. Saving them here is what lets
    # the shipped app drop transformers entirely.
    window = np.asarray(fe.window, dtype=np.float32)
    mel = np.asarray(fe.mel_filters, dtype=np.float32)
    np.savez(FBANK, window=window, mel_filters=mel)
    print(f'fbank tables -> {os.path.basename(FBANK)} '
          f'window{window.shape} mel{mel.shape}', flush=True)

    with torch.no_grad():
        out = model(torch.zeros(1, 99, 160),
                    torch.ones(1, 99, dtype=torch.long), return_dict=True)
    levels = list(out.logits.keys())
    print('output levels:', levels, flush=True)
    if 'phonemes' not in levels:
        print('  WARNING: no "phonemes" level; judging expects logits_phonemes')

    class Wrap(torch.nn.Module):
        def __init__(self, m, levels):
            super().__init__()
            self.m = m
            self.levels = levels

        def forward(self, input_features, attention_mask):
            o = self.m(input_features, attention_mask, return_dict=False)
            d = o[0] if isinstance(o, (list, tuple)) else o
            return tuple(d[l] for l in self.levels)

    wrap = Wrap(model, levels).eval()
    onames = [f'logits_{l}' for l in levels]
    dyn = {'input_features': {0: 'b', 1: 't'},
           'attention_mask': {0: 'b', 1: 't'}}
    for n in onames:
        dyn[n] = {0: 'b', 1: 't'}

    # Export from a window long enough that nothing gets baked in as a constant.
    dummy_f = torch.zeros(1, 499, 160)
    dummy_a = torch.ones(1, 499, dtype=torch.long)

    print('exporting fp32 ONNX (dynamic time axis)...', flush=True)
    t0 = time.time()
    torch.onnx.export(
        wrap, (dummy_f, dummy_a), OUT,
        input_names=['input_features', 'attention_mask'],
        output_names=onames, dynamic_axes=dyn,
        opset_version=17, do_constant_folding=True)
    sz = os.path.getsize(OUT)
    if os.path.exists(OUT + '.data'):
        sz += os.path.getsize(OUT + '.data')
    print(f'EXPORT OK in {time.time()-t0:.0f}s; MB: {sz/1e6:.1f}', flush=True)

    # --- prove the dynamic axis really is dynamic ---
    import onnxruntime as ort
    sess = ort.InferenceSession(OUT, providers=['CPUExecutionProvider'])
    names = [o.name for o in sess.get_outputs()]
    for frames in (99, 250, 499, 800):
        f = np.zeros((1, frames, 160), dtype=np.float32)
        a = np.ones((1, frames), dtype=np.int64)
        r = sess.run(None, {'input_features': f, 'attention_mask': a})
        ph = r[names.index('logits_phonemes')] if 'logits_phonemes' in names \
            else r[0]
        print(f'  frames {frames:>4} -> phoneme logits {ph.shape}', flush=True)
    print('\ndynamic length confirmed. Next: python tools/validate_onnx.py',
          flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
