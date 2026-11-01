# Scorer tools (Al-Muqri 1.2, 31 Oct 2026)

The scripts that ported the Qari Al-Quran scorer to the phone, kept so the phone's
data files can be made again. Each script's top comment says what it does.
Python ones run with `C:/Users/msicu/miniconda3/envs/mizmar/python.exe` and import
`C:/Users/msicu/quran-qari`; JS ones run with `node`. They read and write their
working files in this folder (git-ignored: model output, exam features, learner audio).

**After a new Letter weights run (or a new model), remake the phone's files:**

1. `python scorer_app_audio.py base train` and `... base test` — the clues of the stored
   clips (`scorer_base_*.pkl`); GPU, quran-qari app closed.
2. `python parity_export.py` — exam clips' log-probs and Python answers (`parity.json`).
3. `python export_weights.py ../../www/letter_weights.json` — trees + cut-offs.
4. `python export_verses.py ../../www/verse_sounds.json`, then
   `python add_word_starts.py ../../www/verse_sounds.json ../../www/quran_targets.json`.
5. `node parity_check.js` — scorer.js must match Python (alignment, GOP, clues).
   The card and phone scripts read `letter_weights.json` and `verse_sounds.json` from this
   folder: copy the two new files here before running them.

**Checks:** `stream_emulate.py` + `stream_card.js` (live-mode cutting on the exam),
`cut_card.js` (cutting sounds outside the verse), `app_method_test.py` (the old app's
judging, muaalem.onnx vs amk int8).

**On the phone** (test copy `com.almuqri.app.scorertest`, built with
`./gradlew :app:assembleDebug --init-script ../tools/scorer/scorertest.init.gradle` from
`mobile/android`): `export_phone_clips.py` makes the clips, then `phone_run.js`,
`phone_e2e.js`, `phone_live*.js`, `phone_stream*.js`, `phone_mem.js` drive the app's
WebView over the DevTools socket. Each has the phone's serial at the top (S10
`RF8MA2H994D`, S21 `R5CR20HZTCW`). `exam_marks.json` (used by the card scripts) was made
by a one-off command and is not here.
