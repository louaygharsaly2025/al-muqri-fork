"""Pin down WHY quran-transcript raises on these 8 ayat.

    55:17  90:8  90:9  90:10  106:1  106:2  106:3  106:4

All eight are absent from quran_targets.json, so both apps are missing them —
سورة قريش entirely. The exception is a KeyError inside the library's own
mapping tables, so the questions are:

  * does the WHOLE ayah fail, or only some prefixes?  build_word_spans
    phonetizes every prefix to measure word boundaries, so one bad prefix is
    enough to lose the ayah even when the full text is fine.
  * does it depend on the moshaf settings (madd lengths)?
  * which exact word or word-pair triggers it?

Answering that decides the fix: reorder around a bad prefix, change a setting,
or work out spans another way.

    python tools/diag_phonetizer.py
"""
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quran_transcript import Aya, quran_phonetizer, MoshafAttributes

CASES = [(55, 17), (90, 8), (90, 9), (90, 10),
         (106, 1), (106, 2), (106, 3), (106, 4)]

BASE = dict(rewaya='hafs', madd_monfasel_len=2, madd_mottasel_len=4,
            madd_mottasel_waqf=4, madd_aared_len=2, madd_alleen_len=2)

# Does any other combination of madd settings get through?
VARIANTS = [
    ('shipped        ', dict(BASE)),
    ('aared 4        ', dict(BASE, madd_aared_len=4)),
    ('aared 6        ', dict(BASE, madd_aared_len=6)),
    ('alleen 4       ', dict(BASE, madd_alleen_len=4)),
    ('aared+alleen 6 ', dict(BASE, madd_aared_len=6, madd_alleen_len=6)),
    ('monfasel 4     ', dict(BASE, madd_monfasel_len=4)),
    ('mottasel 5     ', dict(BASE, madd_mottasel_len=5, madd_mottasel_waqf=5)),
]


def try_ph(text, kw):
    try:
        return quran_phonetizer(text, MoshafAttributes(**kw),
                                remove_spaces=True).phonemes, None
    except Exception as exc:
        return None, f'{type(exc).__name__}: {exc}'


def main():
    for sura, aya in CASES:
        uth = Aya(sura, aya).get().uthmani
        words = uth.split()
        print('=' * 72)
        print(f"  {sura}:{aya}   {uth}")
        print(f"  {len(words)} words")

        # 1. the whole ayah, under each moshaf variant
        for name, kw in VARIANTS:
            ph, err = try_ph(uth, kw)
            print(f"    whole [{name}] "
                  + (f"OK  {ph}" if ph else f"FAIL {err}"))

        # 2. every prefix under the shipped settings -- this is what
        #    build_word_spans actually does
        print("    prefixes (what build_word_spans needs):")
        for k in range(1, len(words) + 1):
            ph, err = try_ph(' '.join(words[:k]), BASE)
            mark = 'ok  ' if ph else 'FAIL'
            print(f"      {mark} [{k}] {' '.join(words[:k])}"
                  + ('' if ph else f'   <- {err}'))

        # 3. each word alone, and each adjacent pair
        bad_solo = []
        for w in words:
            ph, err = try_ph(w, BASE)
            if not ph:
                bad_solo.append((w, err))
        print(f"    words alone that fail: "
              + (', '.join(f'{w} ({e})' for w, e in bad_solo)
                 if bad_solo else 'none'))
        bad_pair = []
        for i in range(len(words) - 1):
            ph, err = try_ph(words[i] + ' ' + words[i + 1], BASE)
            if not ph:
                bad_pair.append(f'{words[i]} {words[i+1]}')
        print(f"    pairs that fail: "
              + (', '.join(bad_pair) if bad_pair else 'none'))
        print()

    # one full traceback, so we can see where inside the library it dies
    print('=' * 72)
    print('  full traceback for 106:1')
    try:
        quran_phonetizer(Aya(106, 1).get().uthmani,
                         MoshafAttributes(**BASE), remove_spaces=True)
    except Exception:
        traceback.print_exc()
    return 0


if __name__ == '__main__':
    sys.exit(main())
