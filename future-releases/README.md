# Future releases

Notes and artefacts for work that is **planned but not built**. Anything already
implemented lives in `mobile/` — this folder is only for what is still ahead.

## Shipped from here

**Multiple reciters** (was `v6-multi-reciter/`) is now implemented in `mobile/`:
13 reciters, per-page or whole-surah audio download, timings under
`mobile/www/audio/timings/<slug>/`. The generator moved to
[`tools/gen_reciter_timings.py`](../tools/gen_reciter_timings.py).

[`reciters-full-catalogue.json`](reciters-full-catalogue.json) keeps the full
14-reciter list, including **Abdurrahman as-Sudais**, who is deliberately NOT
shipped: a spot-check returned 2 segments for a 4-word ayah, and bad timings
make the Listen highlight drift out of sync rather than fail visibly. Verify his
data before adding him.

## Planned

### QCF mushaf rendering

Render pages with the King Fahd Complex per-page fonts (one font file per
mushaf page, one ligature glyph per word) instead of flowing Amiri text. Gives a
pixel-faithful reproduction of the printed Madani page — the line and page
positions huffaz navigate by.

**Feasible without losing features.** Selection, judging, green/red, join arrows
and word audio are all keyed by *word index*, not by rendered text, so only the
glyph inside each word element changes.

Data is available from the quran.com API per word:

```
GET /api/v4/verses/by_page/{n}?words=true&word_fields=code_v2,line_number,char_type_name
-> { line_number: 3, code_v2: 'ﱂ', char_type_name: 'word' | 'end' }
```

**The one integration risk:** QCF counts the ayah-end marker (١، ٢، …) as a word
with its own glyph; `quran_targets.json` counts only real words. Filter on
`char_type_name == 'word'` and verify the counts line up across all 6236 ayat
*before* touching the renderer — a wrong mapping puts every verdict on the wrong
word.

**Also needs:** 604 page fonts delivered as an on-demand asset pack (the install
is already ~682 MB), and a renderer that lays out by `line_number` rather than
letting text flow.

### Smaller / deferred

- **Timings size** — `mobile/www/audio/timings/` is ~41 MB in the base module.
  Moving it to on-demand download would cut the install for everyone.
- **iOS port** — the web layer ports as-is via Capacitor; needs a Swift rewrite
  of `MuqriNativePlugin` against `onnxruntime-objc`, an alternative to Play Asset
  Delivery, and a Mac to build on.
