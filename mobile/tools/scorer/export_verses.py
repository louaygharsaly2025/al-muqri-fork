"""Step 3 of porting the scorer (31 Oct): every verse as the letter weights
learned it -- the sounds (`authentic_reference`, graded, with the qalqalah
echo, in this build's symbols, as the Recite page reads it) and each sound's
madd count (`duration.grades_of` with the verse: "2" natural, "4"/"6" a madd
sign, "3" munfasil or 'aridh at the end).

    python export_verses.py <out.json>

Each verse is two strings of equal length: its sounds, one character per
sound (`alphabet[k]` = `symbols[k]`), and its madd counts, one digit per
sound ("" when the verse carries none: madd length is then not judged).
"""
import json
import sys
import time

sys.path.insert(0, r"C:/Users/msicu/quran-qari")
from quran_qari.app.marking import authentic_reference             # noqa: E402
from quran_qari.decoder.constrained import SYMBOLS                 # noqa: E402
from quran_qari.eval import duration                               # noqa: E402
from quran_qari.eval.detection_runner import _to_our_symbols       # noqa: E402
from quran_qari.eval.quranmb import parse_sequence                 # noqa: E402

ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def main(out):
    import quran_transcript as qt

    code = {s: ALPHABET[k] for k, s in enumerate(SYMBOLS)}
    verses, failed, t0 = {}, [], time.time()
    for surah in range(1, 115):
        ayah = 1
        while True:
            try:
                qt.Aya(surah, ayah).get()
            except Exception:                                    # noqa: BLE001
                break
            text = authentic_reference(surah, ayah, graded=True, qalqalah=True)
            raw = parse_sequence(text) if text else []
            ours = _to_our_symbols(raw)
            grades = duration.grades_of(raw, (surah, ayah)) if raw else None
            if (not ours or any(s not in code for s in ours)
                    or (grades is not None and (len(grades) != len(ours)
                                                or any(len(g) != 1 for g in grades)))):
                failed.append(f"{surah}:{ayah}")
            else:
                verses[f"{surah}:{ayah}"] = ["".join(code[s] for s in ours), "".join(grades or [])]
            ayah += 1
        print(f"surah {surah}: {len(verses)} verses, {time.time() - t0:.0f}s", flush=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"symbols": list(SYMBOLS), "alphabet": ALPHABET[:len(SYMBOLS)],
                   "verses": verses}, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{out}: {len(verses)} verses; could not be read: {failed}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
