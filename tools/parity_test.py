"""
PARITY + ACCURACY HARNESS for the judging core.

Two jobs, one corpus:

  1. PARITY -- feed identical cases through judging.py and through
     mobile/www/engine.js (under Node) and fail on ANY disagreement. This is
     the safety net that keeps the desktop and the phone from drifting apart
     again. Two implementations of one algorithm is a deliberate choice; this
     test is the price of it.

  2. ACCURACY -- measure the rules against ground truth, so a change can be
     defended with a number instead of an opinion.

GROUND TRUTH
------------
The stored phonemes in quran_targets.json are the CONNECTED form of a whole
ayah: they assume the reciter began at word 0 and stopped on the last word.
A reciter who says one word alone produces something different -- their own
ibtidaa at the front and their own waqf at the end.

So "what a correct recitation of these words sounds like" is not a slice of
the stored string. It is what the phonetizer produces for those words on
their own, which this harness asks quran-transcript for directly. That makes
the ground truth independent of the code under test.

The phonetizer raises on some isolated fragments (KeyError inside its own
mapping tables). Those cases are skipped and counted, not worked around.

USAGE
-----
    conda activate quran_teacher
    python tools/parity_test.py                # build cases if needed, run all
    python tools/parity_test.py --rebuild      # re-derive the case file
    python tools/parity_test.py --pages 120    # sample size
"""

import argparse
import json
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import judging
from judging import HARAKAT, MADD
from word_map import edge_forms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = os.path.join(ROOT, 'mobile', 'www', 'quran_targets.json')
CASES = os.path.join(ROOT, 'tools', 'parity_cases.json')
NODE_DRIVER = os.path.join(ROOT, 'tools', 'parity_node.js')

MOSHAF_KW = dict(rewaya='hafs', madd_monfasel_len=2, madd_mottasel_len=4,
                 madd_mottasel_waqf=4, madd_aared_len=2, madd_alleen_len=2)


# ---------------------------------------------------------------------------
# The July implementation, kept ONLY so "before" is a measurement and not a
# memory. This is app.py's /selection per-word logic as it stood at 5c6cb9db7.
# Do not fix bugs in here.
# ---------------------------------------------------------------------------

LEGACY_PASS_RATE = 0.34


def legacy_owners_of(spans, pos):
    out = []
    for i, (a, b) in enumerate(spans):
        if a <= pos < b:
            out.append(i)
            if pos == a and i > 0:
                out.insert(0, i - 1)
            break
    return out


def legacy_judge_selection(phonemes, spans, heard, w_from, w_to):
    n_words = len(spans)
    w_from = max(0, min(w_from, n_words - 1))
    w_to = max(w_from, min(w_to, n_words - 1))
    a, b = spans[w_from][0], spans[w_to][1]
    combined = phonemes[a:b]
    owner_map = []
    for pos in range(a, b):
        owners = [w for w in legacy_owners_of(spans, pos) if w_from <= w <= w_to]
        owner_map.append(owners[0] if owners else None)

    ops, _d = judging.edit_ops(combined, heard)
    tally = {}
    for op, i, j in ops:
        owner = owner_map[i] if 0 <= i < len(owner_map) else None
        if owner is None:
            continue
        t = tally.setdefault(owner, {'ok': 0, 'bad': 0, 'exp': '', 'got': '',
                                     'vowel': False, 'madd': 0})
        if op == 'match':
            t['ok'] += 1
            continue
        t['bad'] += 1
        e_ch = combined[i] if i < len(combined) else ''
        g_ch = heard[j] if j < len(heard) else ''
        if e_ch:
            t['exp'] += e_ch
        if g_ch:
            t['got'] += g_ch
        if op == 'replace' and (e_ch in HARAKAT or g_ch in HARAKAT):
            t['vowel'] = True
        if op in ('delete', 'insert') and (e_ch or g_ch) in MADD:
            t['madd'] += 1

    results = []
    for w in range(w_from, w_to + 1):
        t = tally.get(w)
        if not t or (t['ok'] + t['bad']) < 2:
            results.append({'word_idx': w, 'status': 'unknown', 'kind': 'ok'})
            continue
        rate = t['bad'] / (t['ok'] + t['bad'])
        bad = rate > LEGACY_PASS_RATE or t['vowel'] or t['madd'] >= 1
        if not bad:
            k = 'ok'
        elif rate > LEGACY_PASS_RATE:
            k = 'shape'
        elif t['vowel']:
            k = 'vowel'
        else:
            k = 'madd'
        results.append({'word_idx': w, 'status': 'bad' if bad else 'good',
                        'kind': k})
    return results


# ---------------------------------------------------------------------------
# Case construction
# ---------------------------------------------------------------------------

LETTERS = list('ابتثجحخدذرزسشصضطظعغفقكلمنهوي')
VOWELS = list('َُِ')


def constrained_sites(target, heard):
    """Positions in `heard` the stored target actually has an opinion about.

    A recitation's first and last phonemes are its own ibtidaa and waqf -- the
    reciter's hamzat al-wasl, the vowel they silence when they stop. The
    connected target says nothing about those, and the judge is right to
    forgive them. Planting a "mistake" there tests nothing except the
    forgiveness rule, and counting the resulting pass as a MISS understates
    detection: it was 308 of 333 apparent vowel-substitution misses.

    So: align the CORRECT recitation to the target first, and keep only the
    heard positions that map to a strictly interior target position.
    """
    ops, _ = judging.edit_ops(target, heard)
    last = len(target) - 1
    ok = set()
    for op, ii, jj in ops:
        if op in ('match', 'replace') and 0 < ii < last and 0 <= jj < len(heard):
            ok.add(jj)
    return ok


def target_of(case):
    """The corrected target judge_selection will actually compare against."""
    spans = [tuple(s) for s in case['spans']]
    text, _track, _he, _te = judging.span_piece(
        case['phonemes'], spans, case['wFrom'], case['wTo'], case.get('edges'))
    return text


def mutate(heard, sites_ok, rng):
    """Reciter errors, planted only where the target constrains the reciter.

    Returns {family: mutated_heard}, omitting a family when the utterance has
    no suitable site for it.
    """
    def sites(pred):
        return sorted(i for i in sites_ok if pred(heard[i]))

    out = {}

    s = sites(lambda c: c not in HARAKAT and c not in MADD)
    if s:
        i = rng.choice(s)
        alt = rng.choice([c for c in LETTERS if c != heard[i]])
        out['letter-sub'] = heard[:i] + alt + heard[i + 1:]

    s = sites(lambda c: c in VOWELS)
    if s:
        i = rng.choice(s)
        alt = rng.choice([c for c in VOWELS if c != heard[i]])
        out['vowel-sub'] = heard[:i] + alt + heard[i + 1:]

    if len(s) >= 2:
        drop = set(rng.sample(s, 2))
        out['vowel-drop'] = ''.join(c for i, c in enumerate(heard)
                                    if i not in drop)

    # a madd is a REPEATED symbol; shortening it removes one repeat
    for i in sorted(sites_ok):
        if i + 1 < len(heard) and heard[i] in MADD and heard[i + 1] == heard[i]:
            out['madd-short'] = heard[:i] + heard[i + 1:]
            break

    return out


def build_cases(n_pages, seed=20260826):
    from quran_transcript import Aya, quran_phonetizer, MoshafAttributes
    moshaf = MoshafAttributes(**MOSHAF_KW)

    def phonetize(text):
        return quran_phonetizer(text, moshaf, remove_spaces=True).phonemes

    data = json.load(open(TARGETS, encoding='utf-8'))
    keys = sorted(data['pages'].keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    cases = []
    skipped = 0
    no_edge = 0
    for key in keys[:n_pages]:
        sura = int(key.split(':')[0])
        for ayah in data['pages'][key]['ayat']:
            words = ayah['words']
            spans = [tuple(s) for s in ayah['spans']]
            phon = ayah['phonemes']
            if len(spans) != len(words) or not phon:
                continue
            try:
                uth_words = Aya(sura, ayah['aya']).get().uthmani.split()
            except Exception:
                continue
            if len(uth_words) != len(words):
                continue

            # The exact edge corrections. Desktop gets these free at page
            # build (detect_links already phonetizes every word alone);
            # Android reads them precomputed from quran_targets.json.
            edges = edge_forms(' '.join(uth_words), moshaf, quran_phonetizer,
                               phon, spans)
            no_edge += sum(1 for e in edges if e is None)

            picks = []
            for w in range(len(words)):                 # every single word
                picks.append((w, w))
            if len(words) >= 3:                         # one multi-word run
                s = rng.randrange(0, len(words) - 2)
                picks.append((s, s + 2))

            for w_from, w_to in picks:
                text = ' '.join(uth_words[w_from:w_to + 1])
                try:
                    truth = phonetize(text)
                except Exception:
                    skipped += 1
                    continue
                if not truth:
                    skipped += 1
                    continue
                base = {'sura': sura, 'aya': ayah['aya'],
                        'phonemes': phon, 'spans': [list(s) for s in spans],
                        'edges': edges, 'wFrom': w_from, 'wTo': w_to,
                        'words': words[w_from:w_to + 1]}
                cases.append(dict(base, heard=truth, family='correct',
                                  expect='good'))
                if w_from == w_to:
                    ok = constrained_sites(target_of(base), truth)
                    for fam, bad_heard in mutate(truth, ok, rng).items():
                        cases.append(dict(base, heard=bad_heard, family=fam,
                                          expect='bad'))

    return cases, skipped, no_edge


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------

def run_node(cases, placements=()):
    payload = json.dumps({
        'cases': [
            {'phonemes': c['phonemes'], 'spans': c['spans'],
             'heard': c['heard'], 'wFrom': c['wFrom'], 'wTo': c['wTo'],
             'edges': c.get('edges')} for c in cases],
        'placements': [
            {'phon': p['phon'], 'spans': p['spans'], 'heard': p['heard']}
            for p in placements],
    }, ensure_ascii=False)
    p = subprocess.run(['node', NODE_DRIVER], input=payload.encode('utf-8'),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise SystemExit('node driver failed:\n'
                         + p.stderr.decode('utf-8', 'replace'))
    return json.loads(p.stdout.decode('utf-8'))


def placement_cases(cases, rng, want=60):
    """Page-sized targets for judge_placement, built from the same corpus.

    A placement case is a whole page's phonemes plus a phrase recited from
    somewhere inside it -- which is exactly what free "recite anywhere" mode
    has to handle. Some phrases are deliberately taken from a DIFFERENT page,
    so the guards that refuse to place a phrase get exercised too.
    """
    by_page = {}
    for c in cases:
        if c['family'] != 'correct':
            continue
        by_page.setdefault((c['sura'], c['aya']), c)
    rows = list(by_page.values())
    rng.shuffle(rows)

    out = []
    for c in rows[:want]:
        phon = c['phonemes']
        spans = [list(s) for s in c['spans']]
        if len(phon) < 30:
            continue
        # a phrase genuinely inside this ayah
        a = rng.randrange(0, max(1, len(phon) - 20))
        out.append({'phon': phon, 'spans': spans,
                    'heard': phon[a:a + rng.randrange(14, 30)],
                    'kind': 'inside'})
        # and one that is not
        other = rng.choice(rows)
        if other is not c and len(other['phonemes']) > 30:
            out.append({'phon': phon, 'spans': spans,
                        'heard': other['phonemes'][:22], 'kind': 'foreign'})
    return out


def status_of(results, w):
    for r in results:
        if r.get('word_idx') == w:
            return r.get('status')
    return 'unknown'


def rate(hit, total):
    return f"{100.0 * hit / total:5.1f}%  ({hit}/{total})" if total else "   n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pages', type=int, default=120)
    ap.add_argument('--rebuild', action='store_true')
    args = ap.parse_args()

    if args.rebuild or not os.path.exists(CASES):
        print(f"building cases from {args.pages} pages "
              f"(phonetizing, this is the slow part)...")
        cases, skipped, no_edge = build_cases(args.pages)
        json.dump({'cases': cases, 'skipped': skipped, 'no_edge': no_edge},
                  open(CASES, 'w', encoding='utf-8'), ensure_ascii=False)
        print(f"  {len(cases)} cases, {skipped} skipped "
              f"(phonetizer could not render the fragment alone)")
        print(f"  {no_edge} words have NO exact edge correction "
              f"(they fall back to the old heuristic)")
    blob = json.load(open(CASES, encoding='utf-8'))
    cases, skipped = blob['cases'], blob['skipped']
    print(f"{len(cases)} cases  ({skipped} skipped at build time, "
          f"{blob.get('no_edge', 0)} words without an exact edge)\n")

    py_new = [judging.judge_selection(c['phonemes'], [tuple(s) for s in c['spans']],
                                      c['heard'], c['wFrom'], c['wTo'],
                                      c.get('edges'))
              for c in cases]
    py_old = [legacy_judge_selection(c['phonemes'], [tuple(s) for s in c['spans']],
                                     c['heard'], c['wFrom'], c['wTo'])
              for c in cases]
    places = placement_cases(cases, random.Random(7))
    node = run_node(cases, places)
    js = node['selection']
    js_place = node['placement']

    # ---- 1. parity ----
    print("=" * 70)
    print("  PARITY   judging.py  vs  mobile/www/engine.js")
    print("=" * 70)
    mismatches = []
    for c, a, b in zip(cases, py_new, js):
        for w in range(c['wFrom'], c['wTo'] + 1):
            sa, sb = status_of(a, w), status_of(b, w)
            ka = next((r.get('kind') for r in a if r.get('word_idx') == w), None)
            kb = next((r.get('kind') for r in b if r.get('word_idx') == w), None)
            if sa != sb or ka != kb:
                mismatches.append((c, w, sa, ka, sb, kb))
    if mismatches:
        print(f"  {len(mismatches)} DISAGREEMENTS (showing 10):")
        for c, w, sa, ka, sb, kb in mismatches[:10]:
            print(f"    {c['sura']}:{c['aya']} w{w} [{c['family']}] "
                  f"py={sa}/{ka}  js={sb}/{kb}")
            print(f"      heard {c['heard']}")
    else:
        print(f"  judge_selection: identical on all {len(cases)} cases")

    # judge_placement is the newer of the two ports (JS -> Python, for "recite
    # anywhere"), so it gets the same treatment: whole-page targets, phrases
    # from inside and outside, verdicts and refusal reasons compared.
    pmis = []
    for c, b in zip(places, js_place):
        a = judging.judge_placement(c['phon'], [tuple(s) for s in c['spans']],
                                    c['heard'])
        ar = [(r['word'], r['status'], r['kind']) for r in a['results']]
        br = [(r['word'], r['status'], r['kind']) for r in b['results']]
        if ar != br or a.get('reason') != b.get('reason'):
            pmis.append((c, a, b))
    if pmis:
        mismatches += pmis
        print(f"  judge_placement: {len(pmis)} DISAGREEMENTS (showing 5):")
        for c, a, b in pmis[:5]:
            print(f"    [{c['kind']}] py reason={a.get('reason')} "
                  f"n={len(a['results'])}  js reason={b.get('reason')} "
                  f"n={len(b['results'])}")
            print(f"      heard {c['heard']}")
    else:
        print(f"  judge_placement: identical on all {len(places)} cases")

    # ---- 2. accuracy, before and after ----
    fams = sorted({c['family'] for c in cases})
    print()
    print("=" * 70)
    print("  ACCURACY   correct recitations should pass, errors should fail")
    print("=" * 70)
    print(f"  {'family':<12} {'n':>5}   {'before (July)':<20} {'after':<20}")
    print("  " + "-" * 62)
    for fam in fams:
        idx = [i for i, c in enumerate(cases) if c['family'] == fam]
        want_good = cases[idx[0]]['expect'] == 'good'
        old_ok = new_ok = 0
        for i in idx:
            c = cases[i]
            ws = range(c['wFrom'], c['wTo'] + 1)
            if want_good:
                # every selected word must pass
                old_ok += all(status_of(py_old[i], w) in ('good', 'unknown')
                              for w in ws)
                new_ok += all(status_of(py_new[i], w) == 'good' for w in ws)
            else:
                old_ok += any(status_of(py_old[i], w) == 'bad' for w in ws)
                new_ok += any(status_of(py_new[i], w) == 'bad' for w in ws)
        label = 'pass rate' if want_good else 'detection'
        print(f"  {fam:<12} {len(idx):>5}   {rate(old_ok, len(idx)):<20} "
              f"{rate(new_ok, len(idx)):<20}  {label}")

    # (double blame is a live-mode symptom -- see tools/parity_extra.py)
    print()
    return 1 if mismatches else 0


if __name__ == '__main__':
    sys.exit(main())
