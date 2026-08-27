"""Are the stored word boundaries broken? Answer in one second, no phonetizer.

A ZERO-WIDTH span is a word that owns no phonemes. It is unambiguously broken:
no mistake on that word can ever be reported, and errors that belong to it get
blamed on a neighbour. Finding them needs only the spans already in the file --
nothing has to be re-derived, which is why this is instant while
tools/diff_spans.py is not.

    python tools/zero_spans.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = os.path.join(ROOT, 'mobile', 'www', 'quran_targets.json')

with open(TARGETS, encoding='utf-8') as f:
    data = json.load(f)

n_ayat = n_words = 0
zero = []
gaps = []
for key, page in data['pages'].items():
    sura = int(key.split(':')[0])
    for e in page['ayat']:
        spans = [tuple(s) for s in e['spans']]
        words = e.get('words') or []
        phon = e.get('phonemes') or ''
        n_ayat += 1
        n_words += len(spans)
        for i, (a, b) in enumerate(spans):
            if b <= a:
                zero.append((sura, e['aya'],
                             words[i] if i < len(words) else '?'))
        # spans should tile the phoneme string with no gap or overlap
        if spans:
            if spans[0][0] != 0 or spans[-1][1] != len(phon):
                gaps.append((sura, e['aya'], 'does not cover the ayah'))
            for i in range(1, len(spans)):
                if spans[i][0] != spans[i - 1][1]:
                    gaps.append((sura, e['aya'], f'gap/overlap at word {i}'))
                    break

print(f"  {n_ayat} ayat, {n_words} words\n")
print(f"  ZERO-WIDTH spans (word owns no sound -> its mistakes are")
print(f"  unreportable and get blamed on a neighbour)")
print(f"    {len(zero)} of {n_words} words "
      f"({100.0*len(zero)/max(n_words,1):.2f}%)")
for s, a, w in zero[:30]:
    print(f"      {s}:{a}  {w}")
if len(zero) > 30:
    print(f"      ... and {len(zero)-30} more")
print()
print(f"  gap / overlap problems: {len(gaps)}")
for s, a, why in gaps[:15]:
    print(f"      {s}:{a}  {why}")
print()
if zero:
    print("  VERDICT: the stored boundaries are broken. Regenerating is a")
    print("           repair, not a risk — the recomputed spans fix exactly")
    print("           this (see build_word_spans' docstring on 1:4).")
else:
    print("  VERDICT: stored boundaries are structurally sound. The 1,944")
    print("           differences are boundary shuffles, not repairs — leave")
    print("           the file alone and only backfill the 8 missing ayat.")
