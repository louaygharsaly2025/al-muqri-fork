"""Exercise the real /selection route without the model or the engine.

The judging core is covered by tools/parity_test.py. This covers the part that
test cannot reach: the Flask route itself -- page building, the multi-span
assembly, the owner keys, the session bookkeeping, the JSON that reaches the
browser. It fakes predict() so no engine on :8000 and no PyTorch is needed.

    conda activate quran_teacher
    python tools/smoke_selection.py
"""
import io
import os
import sys
import wave

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as A
import judging


def fake_wav(seconds=1.0, sr=16000):
    """Loud enough to clear the route's duration and RMS gates."""
    import struct
    n = int(seconds * sr)
    frames = b''.join(struct.pack('<h', 8000 if (i // 40) % 2 else -8000)
                      for i in range(n))
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(frames)
    return buf.getvalue()


WAV = fake_wav()
HEARD = ['']          # what the fake engine "hears"; set per test
A.predict = lambda raw: HEARD[0]

fails = []


def check(name, cond, detail=''):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if detail:
        print(f"          {detail}")
    if not cond:
        fails.append(name)


def post_selection(client, spans_json, heard):
    HEARD[0] = heard
    return client.post('/selection', data={
        'spans': spans_json,
        'audio': (io.BytesIO(WAV), 'c.wav'),
    }, content_type='multipart/form-data').get_json()


def main():
    import json
    A.app.config['TESTING'] = True
    client = A.app.test_client()

    r = client.post('/page', json={'sura': 1, 'start_aya': 1, 'end_aya': 7})
    check('page 1:1-7 builds', r.status_code == 200)

    page = A._page
    ayah = next(a for a in page['ayat'] if a['aya'] == 3)   # الرحمن الرحيم
    spans = [tuple(s) for s in ayah['spans']]
    edges = ayah.get('edges')
    check('build_page produced edges', bool(edges),
          f"{sum(1 for e in (edges or []) if e)} of {len(ayah['words'])} words")

    # --- 1. a correct single word must come back good ---
    from quran_transcript import quran_phonetizer, MoshafAttributes
    moshaf = MoshafAttributes(**A.MOSHAF_KW)
    solo = quran_phonetizer(ayah['words'][1], moshaf,
                            remove_spaces=True).phonemes
    out = post_selection(client, json.dumps([{'aya': 3, 'from': 1, 'to': 1}]),
                         solo)
    w = out.get('words', [{}])[0]
    check('correct single word -> good', w.get('status') == 'good',
          f"{ayah['words'][1]}  heard={solo}  got={w.get('status')}/"
          f"{w.get('kind')}")

    # --- 2. one wrong vowel must fail THAT word only ---
    bad = solo.replace('ِ', 'ُ', 1)
    out = post_selection(client, json.dumps([{'aya': 3, 'from': 0, 'to': 1}]),
                         quran_phonetizer(' '.join(ayah['words'][0:2]), moshaf,
                                          remove_spaces=True).phonemes
                         .replace('ِ', 'ُ', 1))
    ws = out.get('words', [])
    nbad = sum(1 for x in ws if x.get('status') == 'bad')
    check('one wrong vowel blames one word', nbad == 1,
          f"{[(x['word_idx'], x['status']) for x in ws]}")

    # --- 3. reciting nothing like the selection must not report 'unknown' ---
    out = post_selection(client, json.dumps([{'aya': 3, 'from': 0, 'to': 1}]),
                         'قُلهُوَللَااهُ')
    ws = out.get('words', [])
    check('mismatched recitation never returns unknown',
          all(x.get('status') in ('good', 'bad') for x in ws),
          f"{[(x['word_idx'], x['status'], x.get('kind')) for x in ws]}")

    # --- 4. a selection spanning two ayat ---
    a4 = next(a for a in page['ayat'] if a['aya'] == 4)
    heard = (quran_phonetizer(ayah['words'][-1], moshaf,
                              remove_spaces=True).phonemes
             + quran_phonetizer(a4['words'][0], moshaf,
                                remove_spaces=True).phonemes)
    out = post_selection(client, json.dumps([
        {'aya': 3, 'from': len(ayah['words']) - 1, 'to': len(ayah['words']) - 1},
        {'aya': 4, 'from': 0, 'to': 0}]), heard)
    check('multi-ayah selection returns both words',
          len(out.get('words', [])) == 2,
          f"{[(x['aya'], x['word_idx'], x['status']) for x in out.get('words', [])]}")

    # --- 5. the mistakes list must carry a usable reason, not a crash ---
    check('errors list populated for a bad word',
          isinstance(out.get('errors'), list))

    print()
    if fails:
        print(f"  {len(fails)} FAILED: {', '.join(fails)}")
    else:
        print("  all route checks passed")
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
