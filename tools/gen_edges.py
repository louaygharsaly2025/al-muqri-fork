"""Write per-word edge corrections into mobile/www/quran_targets.json.

WHY
---
A span's slice is the CONNECTED form of the ayah, so its head carries the
previous word's tail (a final haraka, madd repeats, gemination from idgham) and
its tail carries the next word's onset. Judging a selection against the raw
slice failed 24% of CORRECT isolated recitations.

The desktop derives the correction at page-build time, because detect_links
already phonetizes every word on its own so it costs nothing there. The phone
cannot phonetize at all, so it needs the same numbers precomputed. This writes
them.

Per word: [hskip, head, tskip, tail]
    hskip  leading chars of the slice that belong to the PREVIOUS word
    head   what the reciter says instead when starting here (often '')
    tskip  trailing chars that belong to the NEXT word
    tail   what the reciter says instead when stopping here (often '')

null means "no exact correction" -- the phonetizer raises on some isolated
fragments -- and both engines then fall back to the older one-haraka heuristic.
Keep null distinct from [0,"",0,""], which means "checked, nothing to change".

    conda activate quran_teacher
    python tools/gen_edges.py
"""
import json
import os
import sys
import time
from functools import lru_cache

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quran_transcript import Aya, quran_phonetizer, MoshafAttributes
from word_map import derive_edges

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = os.path.join(ROOT, 'mobile', 'www', 'quran_targets.json')

M = MoshafAttributes(rewaya='hafs', madd_monfasel_len=2, madd_mottasel_len=4,
                     madd_mottasel_waqf=4, madd_aared_len=2, madd_alleen_len=2)
BASMALAH = Aya(1, 1).get().uthmani


@lru_cache(maxsize=None)
def solo(word):
    """Standalone phonemes for one word. Words repeat constantly across the
    Qur'an, so memoising turns ~77,000 calls into a few thousand."""
    try:
        return quran_phonetizer(word, M, remove_spaces=True).phonemes
    except Exception:
        return ''


def main():
    with open(TARGETS, encoding='utf-8') as f:
        data = json.load(f)

    t0 = time.time()
    n_ayat = n_words = n_null = n_changed = 0
    seen_suras = set()

    for key, page in data['pages'].items():
        sura = int(key.split(':')[0])
        for ayah in page['ayat']:
            words = ayah.get('words') or []
            spans = ayah.get('spans') or []
            phon = ayah.get('phonemes') or ''
            if len(words) != len(spans) or not phon:
                ayah['edges'] = None
                continue

            # The stored `words` are display forms; the phonetizer needs the
            # Uthmani text. Basmalah rows carry aya 0 or an is_basmalah flag.
            try:
                if ayah.get('is_basmalah') or ayah['aya'] == 0:
                    uth = BASMALAH.split()
                else:
                    uth = Aya(sura, ayah['aya']).get().uthmani.split()
            except Exception:
                ayah['edges'] = None
                continue
            if len(uth) != len(words):
                ayah['edges'] = None
                continue

            edges = []
            for i, w in enumerate(uth):
                s = solo(w)
                if not s:
                    edges.append(None)
                    n_null += 1
                    continue
                a, b = spans[i]
                hskip, head, tskip, tail = derive_edges(s, phon[a:b])
                edges.append([hskip, head, tskip, tail])
                if hskip or tskip or head or tail:
                    n_changed += 1
            ayah['edges'] = edges
            n_ayat += 1
            n_words += len(edges)

        if sura not in seen_suras:
            seen_suras.add(sura)
            if sura % 20 == 0:
                print(f"  ...surah {sura}  ({n_ayat} ayat, "
                      f"{int(time.time()-t0)}s, cache "
                      f"{solo.cache_info().currsize})", flush=True)

    before = os.path.getsize(TARGETS)
    with open(TARGETS, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, separators=(',', ':'))
    after = os.path.getsize(TARGETS)

    print()
    print(f"  ayat        {n_ayat}")
    print(f"  words       {n_words}")
    print(f"  corrected   {n_changed} "
          f"({100.0*n_changed/max(n_words,1):.1f}% need an edge fix)")
    print(f"  no solo     {n_null} (fall back to the heuristic)")
    print(f"  file        {before/1e6:.2f} MB -> {after/1e6:.2f} MB")
    print(f"  time        {int(time.time()-t0)}s")
    return 0


if __name__ == '__main__':
    sys.exit(main())
