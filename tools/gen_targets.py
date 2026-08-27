"""Rebuild the 8 missing ayat in mobile/www/quran_targets.json.

WHY
---
quran-transcript raises KeyError computing madd al-leen at waqf when
madd_alleen_len is 2, so eight ayat were dropped when this file was first
generated -- including the whole of سورة قريش. Both apps have been missing
them ever since: the desktop skipped them when building a page, and the phone
has no data for them at all.

word_map now retries those under a raised madd-leen setting (see
_LEEN_FALLBACK), which phonetizes all eight. This backfills them into the
shipped data so the phone gets them too.

By default it ONLY adds what is missing and leaves every existing entry byte
for byte as it was -- regenerating all 6,348 would silently re-tune targets the
apps have already been judged against. --verify re-derives everything and
reports any entry that would change, without writing.

    conda activate quran_teacher
    python tools/gen_targets.py            # backfill what is missing
    python tools/gen_targets.py --verify   # check the rest still matches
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
    ap.add_argument('--verify', action='store_true',
                    help='re-derive every ayah and report differences; '
                         'writes nothing')
    args = ap.parse_args()

    import app as A
    from quran_transcript import Aya, quran_phonetizer
    from word_map import build_word_spans

    moshaf = A.get_moshaf()
    with open(TARGETS, encoding='utf-8') as f:
        data = json.load(f)

    have = set()
    for key, page in data['pages'].items():
        sura = int(key.split(':')[0])
        for a in page['ayat']:
            have.add((sura, a['aya']))
    print(f"file holds {len(have)} ayat")

    # what does the app think should exist?
    want = []
    for s in range(1, 115):
        n = 0
        for i in range(1, 300):
            try:
                Aya(s, i).get()
                n = i
            except Exception:
                break
        for a in range(1, n + 1):
            want.append((s, a))
    missing = [k for k in want if k not in have]
    print(f"app expects {len(want)} ayat; {len(missing)} missing: {missing}")

    if args.verify:
        changed = []
        for key, page in data['pages'].items():
            sura = int(key.split(':')[0])
            for entry in page['ayat']:
                if entry.get('is_basmalah') or entry['aya'] == 0:
                    continue
                try:
                    uth = Aya(sura, entry['aya']).get().uthmani
                    ph, spans = build_word_spans(uth, moshaf, quran_phonetizer)
                except Exception as exc:
                    changed.append((sura, entry['aya'], f'raises: {exc}'))
                    continue
                if ph != entry['phonemes']:
                    changed.append((sura, entry['aya'], 'phonemes differ'))
                elif [list(s) for s in spans] != entry['spans']:
                    changed.append((sura, entry['aya'], 'spans differ'))
        print(f"\n{len(changed)} existing entries would change")
        for s, a, why in changed[:40]:
            print(f"   {s}:{a}  {why}")
        if not changed:
            print("  every existing target still re-derives identically —"
                  " the leen fallback changed nothing it should not have")
        return 0

    if not missing:
        print("nothing to backfill")
        return 0

    # Which page does each missing ayah belong to? Insert it into the page
    # whose key range contains it, keeping the ayat in order.
    added = 0
    for sura, aya in missing:
        try:
            uth = Aya(sura, aya).get().uthmani
            ph, spans = build_word_spans(uth, moshaf, quran_phonetizer)
        except Exception as exc:
            print(f"  {sura}:{aya} STILL FAILS: {exc}")
            continue
        entry = {'aya': aya, 'words': uth.split(), 'phonemes': ph,
                 'spans': [list(s) for s in spans]}

        target_key = None
        for key in data['pages']:
            parts = key.split(':')
            if int(parts[0]) != sura:
                continue
            lo, hi = int(parts[1]), int(parts[2])
            if lo <= aya <= hi:
                target_key = key
                break
        if target_key is None:
            print(f"  {sura}:{aya} has no page in the file — skipped")
            continue
        ayat = data['pages'][target_key]['ayat']
        ayat.append(entry)
        ayat.sort(key=lambda e: e['aya'])
        added += 1
        print(f"  + {sura}:{aya} -> page {target_key} "
              f"({len(entry['words'])} words, {len(ph)} phonemes)")

    before = os.path.getsize(TARGETS)
    with open(TARGETS, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, separators=(',', ':'))
    print(f"\nadded {added}; {before/1e6:.2f} MB -> "
          f"{os.path.getsize(TARGETS)/1e6:.2f} MB")
    print("next: python tools/gen_edges.py")
    return 0


if __name__ == '__main__':
    sys.exit(main())
