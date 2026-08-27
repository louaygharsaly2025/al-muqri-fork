"""Is quran_targets.json's word-boundary data stale, and if so is it WORSE?

gen_targets.py --verify reported 1,944 ayat where the stored spans differ from
what build_word_spans now produces -- and never a phoneme difference. So the
sound is identical and only the word boundaries moved.

build_word_spans was fixed after that file was generated:

    "A word that fuses entirely into its neighbour yields no growth. Such a run
     of words is given the gap between the last real boundary and the NEXT real
     boundary... (Before this, 1:4 gave يَوْمِ a zero-width span, so a kasra
     error on مَـٰلِكِ was blamed on ٱلدِّينِ.)"

A ZERO-WIDTH span is unambiguously broken: the word owns no phonemes, so no
mistake on it can ever be reported, and errors that belong to it land on a
neighbour. This counts them on both sides. If the stored file has them and the
recomputed spans do not, the file is stale and the phone has been judging on
bad boundaries.

    python tools/diff_spans.py
    python tools/diff_spans.py --show 1:4 55:1
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = os.path.join(ROOT, 'mobile', 'www', 'quran_targets.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--show', nargs='*', default=['1:4'],
                    help='sura:aya to print in full')
    ap.add_argument('--limit', type=int, default=0,
                    help='stop after N ayat (0 = all)')
    args = ap.parse_args()

    import app as A
    from quran_transcript import Aya, quran_phonetizer
    from word_map import build_word_spans

    moshaf = A.get_moshaf()
    with open(TARGETS, encoding='utf-8') as f:
        data = json.load(f)

    show = set(args.show)
    n = same = differ = 0
    old_zero = new_zero = 0
    old_zero_ayat, new_zero_ayat = [], []
    both_ok = 0

    for key, page in data['pages'].items():
        sura = int(key.split(':')[0])
        for entry in page['ayat']:
            if entry.get('is_basmalah') or entry['aya'] == 0:
                continue
            aya = entry['aya']
            try:
                uth = Aya(sura, aya).get().uthmani
                ph, spans = build_word_spans(uth, moshaf, quran_phonetizer)
            except Exception:
                continue
            n += 1
            old = [tuple(s) for s in entry['spans']]
            new = [tuple(s) for s in spans]

            oz = sum(1 for a, b in old if b <= a)
            nz = sum(1 for a, b in new if b <= a)
            if oz:
                old_zero += oz
                if len(old_zero_ayat) < 25:
                    old_zero_ayat.append(f'{sura}:{aya}')
            if nz:
                new_zero += nz
                if len(new_zero_ayat) < 25:
                    new_zero_ayat.append(f'{sura}:{aya}')

            if old == new:
                same += 1
            else:
                differ += 1
                if oz and not nz:
                    both_ok += 1

            if f'{sura}:{aya}' in show:
                words = uth.split()
                print(f"\n  {sura}:{aya}  {uth}")
                print(f"  phonemes: {ph}")
                print(f"  {'word':<16} {'stored':<12} {'recomputed':<12}")
                print("  " + "-" * 52)
                for i, w in enumerate(words):
                    o = old[i] if i < len(old) else None
                    v = new[i] if i < len(new) else None
                    flag = ''
                    if o and o[1] <= o[0]:
                        flag += '  <- stored is ZERO-WIDTH'
                    if o != v:
                        flag += '' if flag else '  <- moved'
                    print(f"  {w:<16} {str(o):<12} {str(v):<12}{flag}")
                for lbl, sp in (('stored ', old), ('recomp ', new)):
                    print(f"  {lbl}slices: "
                          + ' | '.join(ph[a:b] for a, b in sp))

            if args.limit and n >= args.limit:
                break
        if args.limit and n >= args.limit:
            break

    print(f"\n  compared      {n} ayat")
    print(f"  identical     {same}")
    print(f"  spans moved   {differ}")
    print()
    print(f"  ZERO-WIDTH spans (a word owning no phonemes — mistakes on it can")
    print(f"  never be reported, and its errors land on a neighbour):")
    print(f"    stored file   {old_zero}   e.g. {', '.join(old_zero_ayat[:12])}")
    print(f"    recomputed    {new_zero}   "
          + (f"e.g. {', '.join(new_zero_ayat[:12])}" if new_zero else "(none)"))
    print(f"    ayat the recompute REPAIRS: {both_ok}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
