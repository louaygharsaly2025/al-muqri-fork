"""Why do correct recitations still fail? Group the residual failures by the
shape of the edit ops, so the answer is a category and not an anecdote."""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import judging
from judging import HARAKAT, MADD

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
blob = json.load(open(os.path.join(ROOT, 'tools', 'parity_cases.json'),
                      encoding='utf-8'))
cases = [c for c in blob['cases'] if c['family'] == 'correct']

buckets = collections.Counter()
samples = collections.defaultdict(list)

for c in cases:
    spans = [tuple(s) for s in c['spans']]
    res = judging.judge_selection(c['phonemes'], spans, c['heard'],
                                  c['wFrom'], c['wTo'], c.get('edges'))
    if all(r['status'] == 'good' for r in res):
        continue
    target, _tr, _he, _te = judging.span_piece(
        c['phonemes'], spans, c['wFrom'], c['wTo'], c.get('edges'))
    ops, _ = judging.edit_ops(target, c['heard'])
    diffs = [(op, ii, jj) for op, ii, jj in ops if op != 'match']
    last = len(target) - 1

    # where do the differences sit, and what are they made of?
    tailish = all(ii >= last - 3 for _op, ii, _jj in diffs) if diffs else False
    headish = all(ii <= 2 for _op, ii, _jj in diffs) if diffs else False
    chars = set()
    for op, ii, jj in diffs:
        if ii < len(target):
            chars.add(target[ii])
        if jj < len(c['heard']):
            chars.add(c['heard'][jj])
    only_madd = chars and all(ch in MADD or ch in HARAKAT for ch in chars)
    all_madd = chars and all(ch in MADD for ch in chars)

    if tailish and all_madd:
        k = 'tail: madd length only (waqf lengthening)'
    elif tailish and only_madd:
        k = 'tail: madd + haraka (waqf)'
    elif tailish:
        k = 'tail: other'
    elif headish and only_madd:
        k = 'head: haraka/madd (ibtidaa)'
    elif headish:
        k = 'head: other'
    elif only_madd:
        k = 'interior: haraka/madd'
    else:
        k = 'interior: consonant'
    buckets[k] += 1
    if len(samples[k]) < 3:
        samples[k].append((c, target, diffs))

tot = len(cases)
fail = sum(buckets.values())
print(f"correct recitations: {tot}, failing: {fail} ({100.0*fail/tot:.1f}%)\n")
for k, n in buckets.most_common():
    print(f"  {n:>5}  {100.0*n/fail:5.1f}% of failures   {k}")
print()
for k, _n in buckets.most_common(4):
    print("=" * 70)
    print(f"  {k}")
    for c, target, diffs in samples[k]:
        print(f"    {c['sura']}:{c['aya']} w{c['wFrom']}-{c['wTo']} "
              f"{' '.join(c['words'])}")
        print(f"      want  {target}")
        print(f"      heard {c['heard']}")
        print(f"      ops   {diffs[:8]}")
