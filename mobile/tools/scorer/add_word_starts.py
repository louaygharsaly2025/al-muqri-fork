"""Hooking the scorer into Al-Muqri (31 Oct): which word of the page each
sound of verse_sounds.json belongs to, so a marked sound turns its word red.

The app's words are its own (quran_targets.json: each verse's phonemes in
muaalem's script and each word's stretch of them). Each word's stretch is
converted to this build's symbols and lined up with the verse's sounds
(Needleman-Wunsch, as mdd.align); a sound takes the word of the sound it
lines up with, or of the sound before it when it lines up with nothing.

    python add_word_starts.py <verse_sounds.json> <quran_targets.json>
        adds a third entry to every verse: the first sound of each app word
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:/Users/msicu/quran-qari")
from quran_qari.eval.adapters import convert                        # noqa: E402
from quran_qari.eval.mdd import EPS, align                           # noqa: E402


def main(vpath, tpath):
    v = json.loads(Path(vpath).read_text(encoding="utf-8"))
    t = json.loads(Path(tpath).read_text(encoding="utf-8"))
    dec = dict(zip(v["alphabet"], v["symbols"]))
    targets = {}
    for key, page in t["pages"].items():
        sura = key.split(":")[0]
        for a in page["ayat"]:
            targets[f"{sura}:{a['aya']}"] = a
    matched = total = no_target = empty_words = 0
    for key, entry in v["verses"].items():
        a = targets.get(key)
        ours = [dec[ch] for ch in entry[0]]
        if a is None:
            no_target += 1
            entry[2:] = [[]]
            continue
        app, word_of = [], []
        for w, (s, e) in enumerate(a["spans"]):
            syms = convert(list(a["phonemes"][s:e]), "muaalem").symbols
            app += syms
            word_of += [w] * len(syms)
        x, y = align(ours, app)
        sound_word, j, last = [], -1, None
        pending = 0
        for p, q in zip(x, y):
            if q != EPS:
                j += 1
            if p == EPS:
                continue
            if q != EPS:
                w = word_of[j]
                if p == q:
                    matched += 1
                sound_word += [w] * (pending + 1) if last is None else [w]
                if last is None:
                    pending = 0
                last = w
            elif last is None:
                pending += 1            # before any partner: takes the first word met
            else:
                sound_word.append(last)
        sound_word += [last if last is not None else 0] * pending if len(sound_word) < len(ours) else []
        total += len(ours)
        assert len(sound_word) == len(ours), key
        n_words = len(a["spans"])
        starts = []
        for w in range(n_words):
            k = next((i for i, sw in enumerate(sound_word) if sw >= w), len(ours))
            starts.append(k)
        empty_words += sum(1 for w in range(n_words)
                           if (starts[w + 1] if w + 1 < n_words else len(ours)) == starts[w])
        entry[2:] = [starts]
    v["about_words"] = "third entry per verse: the first sound of each word as the app numbers them"
    Path(vpath).write_text(json.dumps(v, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{len(v['verses'])} verses; no app words for {no_target}; sounds lined up with the "
          f"same sound {matched / total:.1%}; words left with no sound {empty_words}; "
          f"{Path(vpath).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
