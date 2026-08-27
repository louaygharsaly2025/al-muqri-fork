"""Two measurements the main harness cannot make from /selection alone.

  1. DOUBLE BLAME lives in live mode (app.py score_words), not in /selection:
     /selection always picked owners[0], so it never showed the symptom. The
     honest measurement is of owners_of itself, over the whole corpus.

  2. The edge forgiveness buys a lower false-failure rate by giving up some
     detection AT the edges. Measure exactly how much, and where.
"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import judging
from judging import HARAKAT, MADD
from word_map import owners_of

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def legacy_owners_of(spans, pos):
    out = []
    for i, (a, b) in enumerate(spans):
        if a <= pos < b:
            out.append(i)
            if pos == a and i > 0:
                out.insert(0, i - 1)
            break
    return out


print("=" * 70)
print("  DOUBLE BLAME   owners_of over the whole corpus")
print("=" * 70)
data = json.load(open(os.path.join(ROOT, 'mobile', 'www', 'quran_targets.json'),
                      encoding='utf-8'))
seen, pos_total, old_two, new_two, moved = set(), 0, 0, 0, 0
for key, page in data['pages'].items():
    for ayah in page['ayat']:
        ident = (key.split(':')[0], ayah['aya'])
        if ident in seen:
            continue
        seen.add(ident)
        spans = [tuple(s) for s in ayah['spans']]
        phon = ayah['phonemes']
        for pos in range(len(phon)):
            pos_total += 1
            o = legacy_owners_of(spans, pos)
            n = owners_of(spans, pos, phon[pos])
            if len(o) > 1:
                old_two += 1
                if n != [o[-1]]:
                    moved += 1        # blame moved to the word that ENDS here
            if len(n) > 1:
                new_two += 1
print(f"  {len(seen)} ayat, {pos_total} phoneme positions")
print(f"  positions blamed on TWO words:  before {old_two}"
      f" ({100.0*old_two/pos_total:.2f}%)   after {new_two}"
      f" ({100.0*new_two/pos_total:.2f}%)")
print(f"  of those, blame moved to the PREVIOUS word (a boundary haraka):"
      f" {moved} ({100.0*moved/max(old_two,1):.1f}%)")
print(f"  the rest now belong to the word that starts there.")

blob = json.load(open(os.path.join(ROOT, 'tools', 'parity_cases.json'),
                      encoding='utf-8'))

print()
print("=" * 70)
print("  CORRECT RECITATIONS   where the evidence actually is")
print("=" * 70)
print("  A SINGLE-word target is rebuilt as head+interior+tail, which for one")
print("  word is just its standalone phonemes -- the same string the harness")
print("  uses as ground truth. That 100% is tautological and proves nothing.")
print("  A MULTI-word run is built from three separately derived pieces and")
print("  compared against one phonetization of the whole phrase. That is the")
print("  number that means something.\n")
single = multi = single_ok = multi_ok = 0
for c in blob['cases']:
    if c['family'] != 'correct':
        continue
    spans = [tuple(s) for s in c['spans']]
    res = judging.judge_selection(c['phonemes'], spans, c['heard'],
                                  c['wFrom'], c['wTo'], c.get('edges'))
    ok = all(r['status'] == 'good' for r in res)
    if c['wFrom'] == c['wTo']:
        single += 1; single_ok += ok
    else:
        multi += 1; multi_ok += ok
print(f"  single word   {100.0*single_ok/max(single,1):5.1f}%  "
      f"({single_ok}/{single})   <- tautological")
print(f"  multi-word    {100.0*multi_ok/max(multi,1):5.1f}%  "
      f"({multi_ok}/{multi})   <- the real test")

print()
print("=" * 70)
print("  UNDETECTED MISTAKES   why each one got away")
print("=" * 70)
missed = collections.Counter()
samples = collections.defaultdict(list)
for c in blob['cases']:
    if c['expect'] != 'bad':
        continue
    spans = [tuple(s) for s in c['spans']]
    res = judging.judge_selection(c['phonemes'], spans, c['heard'],
                                  c['wFrom'], c['wTo'], c.get('edges'))
    if any(r['status'] == 'bad' for r in res):
        continue
    target, _tr, he, te = judging.span_piece(
        c['phonemes'], spans, c['wFrom'], c['wTo'], c.get('edges'))
    ops, _ = judging.edit_ops(target, c['heard'])
    diffs = [(op, ii, jj) for op, ii, jj in ops if op != 'match']
    last = len(target) - 1
    exact = 'exact edges' if (he and te) else 'FALLBACK edges'
    if not diffs:
        where = 'the mutation re-aligned to a zero-cost match'
    elif all(ii >= last for _o, ii, _j in diffs):
        where = 'all at the waqf edge'
    elif all(ii <= 0 for _o, ii, _j in diffs):
        where = 'all at the ibtidaa edge'
    else:
        where = 'real diff, under threshold'
    missed[(c['family'], exact, where)] += 1
    k = (c['family'], where)
    if len(samples[k]) < 2:
        samples[k].append((c, target, diffs))

for fam in sorted({f for f, _e, _w in missed}):
    tot = sum(n for (f, _e, _w), n in missed.items() if f == fam)
    print(f"\n  {fam}: {tot} undetected")
    for (f, e, w), n in sorted(missed.items(), key=lambda kv: -kv[1]):
        if f == fam:
            print(f"      {n:>4}  [{e}]  {w}")

for (fam, where), rows in list(samples.items())[:6]:
    print(f"\n  --- {fam} / {where}")
    for c, target, diffs in rows:
        print(f"    {c['sura']}:{c['aya']} w{c['wFrom']} "
              f"{' '.join(c['words'])}")
        print(f"      want  {target}")
        print(f"      heard {c['heard']}")
        print(f"      ops   {diffs[:6]}")
