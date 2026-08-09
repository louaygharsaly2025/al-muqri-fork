"""Pre-generate word-timing JSONs for ANY reciter in reciters.json, from the QUL API.

Generalised from tools/gen_husary_timings.py (which is hardcoded to Husary, QUL
recitation id 20). Output, one folder per reciter:

    mobile/www/audio/timings/<slug>/SSS.json
        = { "<aya>": [ {word_idx, start_ms, end_ms}, ... ], ... }

Usage:
    python gen_reciter_timings.py                  # every reciter in reciters.json
    python gen_reciter_timings.py alafasy husaryMuallim
    python gen_reciter_timings.py --check          # only report coverage, write nothing

Each reciter is ~3.6 MB. Bundling all 14 is ~51 MB, which is too much for the
base module — pick a handful, or serve the rest on demand.
"""
import os, sys, json, time, requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT_ROOT = os.path.join(ROOT, "mobile", "www", "audio", "timings")
API = "https://qul.tarteel.ai/api/v1/audio/ayah_segments/{qul_id}"

with open(os.path.join(HERE, "reciters.json"), encoding="utf-8") as fh:
    CATALOG = json.load(fh)["reciters"]


def fetch_surah(qul_id, sura):
    """Return {aya: [{word_idx,start_ms,end_ms}, ...]} for one surah.

    NOTE: the API paginates via `from=` (the `page` param is ignored and loops
    forever) — same trap as the original Husary script.
    """
    ayat, frm = {}, 1
    while True:
        r = requests.get(API.format(qul_id=qul_id),
                         params={"surah": sura, "from": frm}, timeout=20)
        r.raise_for_status()
        segs = r.json().get("segments") or {}
        if not segs:
            break
        mx = 0
        for key, entry in segs.items():
            aya = int(key.split(":")[1])
            mx = max(mx, aya)
            out = []
            for raw in entry.get("segments") or []:
                if not isinstance(raw, (list, tuple)) or len(raw) not in (3, 4):
                    continue
                wi, s, e = (raw[0], raw[2], raw[3]) if len(raw) == 4 else raw
                try:
                    wi, s, e = int(wi), int(s), int(e)
                except (TypeError, ValueError):
                    continue
                if wi < 0 or s < 0 or e <= s:
                    continue
                out.append({"word_idx": wi, "start_ms": s, "end_ms": e})
            if out:
                ayat[aya] = sorted(out, key=lambda x: x["word_idx"])
        if mx < frm:                      # no forward progress -> done
            break
        frm = mx + 1
    return ayat


def run(rec, check_only=False):
    slug, qul_id = rec["slug"], rec["qul_id"]
    out_dir = os.path.join(OUT_ROOT, slug)
    if not check_only:
        os.makedirs(out_dir, exist_ok=True)
    total = 0
    for sura in range(1, 115):
        try:
            ayat = fetch_surah(qul_id, sura)
        except Exception as ex:
            print(f"  {slug} sura {sura} FAIL: {ex}", flush=True)
            continue
        if not check_only:
            with open(os.path.join(out_dir, f"{sura:03d}.json"), "w",
                      encoding="utf-8") as fh:
                json.dump({str(a): ayat[a] for a in sorted(ayat)}, fh,
                          ensure_ascii=False, separators=(",", ":"))
        total += len(ayat)
        if check_only and sura == 1:
            break
        time.sleep(0.05)
    if check_only:
        print(f"  {slug}: surah 1 -> {total} ayat with segments")
        return
    size = sum(os.path.getsize(os.path.join(out_dir, f))
               for f in os.listdir(out_dir))
    print(f"  {slug}: {total} ayat, {size/1e6:.2f} MB", flush=True)
    if total < 6000:
        print(f"  !! {slug} looks incomplete (expected ~6236 ayat) — do not ship",
              flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    check = "--check" in sys.argv
    wanted = [r for r in CATALOG if not args or r["slug"] in args]
    if not wanted:
        sys.exit(f"no match. known slugs: {', '.join(r['slug'] for r in CATALOG)}")
    print(f"{'checking' if check else 'generating'} {len(wanted)} reciter(s)")
    for rec in wanted:
        run(rec, check_only=check)
    print("DONE")
