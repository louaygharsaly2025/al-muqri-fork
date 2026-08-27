"""Find every ayah the app would DROP, across all 114 suras.

Al-Muqri showed سورة الرحمن with ayah 17 missing: the page went ١٦ → ١٨ with
nothing in between and no error anywhere. build_page() catches an exception per
ayah and `continue`s, so any ayah the phonetizer chokes on disappears from the
mushaf silently. A Qur'an app must never quietly omit a verse.

This checks three separate things, cheapest first:

  1. TEXT      -- Aya(sura, aya).get() works for every ayah
  2. COVERAGE  -- sura_pages() tiles 1..n exactly: no gap, no overlap
  3. PHONEMES  -- build_word_spans() succeeds (this is the slow one, and the
                  stage that was actually dropping ayat), cross-checked against
                  quran_targets.json which already holds all 6,348

    python tools/check_pages.py              # stages 1 and 2, seconds
    python tools/check_pages.py --deep       # + stage 3, several minutes
    python tools/check_pages.py --deep --sura 55
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = os.path.join(ROOT, 'mobile', 'www', 'quran_targets.json')


def load_targets():
    if not os.path.exists(TARGETS):
        return {}
    with open(TARGETS, encoding='utf-8') as f:
        data = json.load(f)
    out = {}
    for key, page in data['pages'].items():
        sura = int(key.split(':')[0])
        for a in page['ayat']:
            out[(sura, a['aya'])] = a
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deep', action='store_true',
                    help='also run the phonetizer (slow, but it is the stage '
                         'that drops ayat)')
    ap.add_argument('--sura', type=int, default=0, help='check one sura only')
    args = ap.parse_args()

    import app as A
    from quran_transcript import Aya, quran_phonetizer
    from word_map import build_word_spans

    tgt = load_targets()
    print(f"quran_targets.json: {len(tgt)} ayat\n")

    suras = [args.sura] if args.sura else list(range(1, 115))
    counts = {}
    bad_text, bad_cover, bad_phon, missing_tgt = [], [], [], []

    # ---- 1. text ----
    t0 = time.time()
    for s in suras:
        n = 0
        for i in range(1, 300):
            try:
                Aya(s, i).get()
                n = i
            except Exception:
                break
        counts[s] = n
        if not n:
            bad_text.append((s, 0, 'no ayat at all'))
    total = sum(counts.values())
    print(f"1. TEXT       {len(suras)} suras, {total} ayat "
          f"({time.time()-t0:.0f}s)")
    for s, a, why in bad_text:
        print(f"     sura {s}: {why}")

    # ---- 2. page coverage ----
    for s in suras:
        n = counts[s]
        if not n:
            continue
        pages = A.sura_pages(s, n)
        seen = set()
        for a, b in pages:
            for x in range(a, b + 1):
                if x in seen:
                    bad_cover.append((s, x, 'covered by two pages'))
                seen.add(x)
        for x in range(1, n + 1):
            if x not in seen:
                bad_cover.append((s, x, 'not on any page'))
    print(f"2. COVERAGE   {'OK' if not bad_cover else str(len(bad_cover))+' PROBLEMS'}")
    for s, a, why in bad_cover[:40]:
        print(f"     {s}:{a}  {why}")

    # ---- 3. phonemes (the stage that was dropping ayat) ----
    if args.deep:
        moshaf = A.get_moshaf()
        t0 = time.time()
        done = 0
        for s in suras:
            for a in range(1, counts[s] + 1):
                done += 1
                if (s, a) not in tgt:
                    missing_tgt.append((s, a))
                try:
                    uth = Aya(s, a).get().uthmani
                except Exception as exc:
                    bad_text.append((s, a, f'text: {exc}'))
                    continue
                try:
                    ph, spans = build_word_spans(uth, moshaf, quran_phonetizer)
                except Exception as exc:
                    bad_phon.append((s, a, f'{type(exc).__name__}: {exc}'))
                    continue
                if len(spans) != len(uth.split()):
                    bad_phon.append((s, a, f'{len(spans)} spans for '
                                           f'{len(uth.split())} words'))
            if s % 10 == 0:
                print(f"     ...sura {s}  ({done} ayat, "
                      f"{int(time.time()-t0)}s, {len(bad_phon)} bad)",
                      flush=True)
        print(f"3. PHONEMES   {'OK' if not bad_phon else str(len(bad_phon))+' WOULD BE DROPPED'}"
              f"  ({time.time()-t0:.0f}s)")
        for s, a, why in bad_phon[:60]:
            has = 'in quran_targets' if (s, a) in tgt else 'NOT in targets'
            print(f"     {s}:{a}  {why}   [{has}]")
        if missing_tgt:
            print(f"     {len(missing_tgt)} ayat missing from quran_targets.json"
                  f" (the phone would lack them too): {missing_tgt[:12]}")
    else:
        print("3. PHONEMES   skipped (pass --deep)")

    bad = bad_text + bad_cover + bad_phon
    print()
    print(f"  {len(bad)} problem(s)" if bad else "  no ayat would be dropped")
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
