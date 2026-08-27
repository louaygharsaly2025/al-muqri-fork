"""Prototype: derive EXACT edge forms per word, then validate the construction.

A span's slice is the CONNECTED form, so its head carries the previous word's
tail (madd repeats, idgham gemination, a final haraka) and its tail carries the
next word's onset. The current rules approximate the correction: drop one
leading haraka, forgive one trailing position. That leaves 24% of correct
isolated recitations failing.

The exact correction is available: align the word's STANDALONE phonemes against
its slice, and the two ends fall out.

    slice  ۦۦوَلَاا      solo  وَلَاا      -> hskip 2, head ''
    slice  ممممِنه      solo  مِنه        -> hskip 3, head ''
    slice  نںںںتَهُۥۥ   solo  ءِںںںتَهُۥۥ -> hskip 1, head 'ءِ'
    slice  مَاالِكِ     solo  مَاالِك     -> tskip 1, tail ''

THE VALIDATION THAT MATTERS
---------------------------
For a SINGLE word the corrected target is just `solo`, which equals the
harness's ground truth -- so a 100% pass rate there proves nothing.

A MULTI-WORD run is the real test. Its target is built from three separately
derived pieces: this word's standalone head, the ayah-level CONNECTED interior,
and the last word's standalone tail. Ground truth is a single phonetization of
the whole phrase. Those are different constructions; if they agree, the
construction is right.
"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import judging

MOSHAF_KW = dict(rewaya='hafs', madd_monfasel_len=2, madd_mottasel_len=4,
                 madd_mottasel_waqf=4, madd_aared_len=2, madd_alleen_len=2)


def derive_edges(solo, slice_):
    """(hskip, head, tskip, tail) turning the connected slice into the form a
    reciter produces when they start and stop on this word."""
    if not solo or not slice_:
        return 0, '', 0, ''
    ops, _ = judging.edit_ops(slice_, solo)
    matches = [(ii, jj) for op, ii, jj in ops if op == 'match']
    if not matches:
        return 0, '', 0, ''
    fi, fj = matches[0]
    li, lj = matches[-1]
    return fi, solo[:fj], len(slice_) - 1 - li, solo[lj + 1:]


def main():
    from quran_transcript import Aya, quran_phonetizer, MoshafAttributes
    moshaf = MoshafAttributes(**MOSHAF_KW)
    ph = lambda t: quran_phonetizer(t, moshaf, remove_spaces=True).phonemes

    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data = json.load(open(os.path.join(ROOT, 'mobile', 'www',
                                       'quran_targets.json'), encoding='utf-8'))
    import random
    keys = sorted(data['pages'].keys())
    random.Random(20260826).shuffle(keys)

    head_hist, tail_hist = collections.Counter(), collections.Counter()
    exact = near = total = 0
    solo_fail = 0
    examples = []

    for key in keys[:25]:
        sura = int(key.split(':')[0])
        for ayah in data['pages'][key]['ayat']:
            spans = [tuple(s) for s in ayah['spans']]
            full = ayah['phonemes']
            try:
                words = Aya(sura, ayah['aya']).get().uthmani.split()
            except Exception:
                continue
            if len(words) != len(spans):
                continue

            edges = []
            for w, word in enumerate(words):
                a, b = spans[w]
                try:
                    solo = ph(word)
                except Exception:
                    solo = ''
                    solo_fail += 1
                edges.append(derive_edges(solo, full[a:b]))
                head_hist[edges[-1][0]] += 1
                tail_hist[edges[-1][2]] += 1

            # ---- the real test: multi-word runs ----
            for w_from in range(len(words)):
                for w_to in range(w_from + 1, min(w_from + 4, len(words))):
                    try:
                        truth = ph(' '.join(words[w_from:w_to + 1]))
                    except Exception:
                        continue
                    hskip, head, _ht, _hl = edges[w_from]
                    _th, _tt, tskip, tail = edges[w_to]
                    a = spans[w_from][0] + hskip
                    b = spans[w_to][1] - tskip
                    if a >= b:
                        continue
                    built = head + full[a:b] + tail
                    total += 1
                    if built == truth:
                        exact += 1
                    else:
                        _o, d = judging.edit_ops(built, truth)
                        if d <= 1:
                            near += 1
                        elif len(examples) < 6:
                            examples.append((sura, ayah['aya'], w_from, w_to,
                                             built, truth, d))

    print(f"leading chars that belong to the PREVIOUS word (hskip):")
    for k in sorted(head_hist)[:8]:
        print(f"    {k}: {head_hist[k]:>6}")
    print(f"trailing chars that belong to the NEXT word (tskip):")
    for k in sorted(tail_hist)[:8]:
        print(f"    {k}: {tail_hist[k]:>6}")
    print(f"\nstandalone phonetization failed for {solo_fail} words")
    print(f"\nMULTI-WORD RUNS: built target vs independent phonetization")
    print(f"  exact match   {100.0*exact/total:5.1f}%  ({exact}/{total})")
    print(f"  within 1 edit {100.0*(exact+near)/total:5.1f}%")
    for s, a, wf, wt, built, truth, d in examples:
        print(f"\n  {s}:{a} w{wf}-{wt}  dist {d}")
        print(f"    built {built}")
        print(f"    truth {truth}")


if __name__ == '__main__':
    main()
