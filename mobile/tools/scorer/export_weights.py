"""Step 3 of porting the scorer (31 Oct): the letter weights as a small JSON
file the phone reads, and the Python scores scorer.js must reproduce.

    python export_weights.py <out.json>
        letter weights learned on the training-side clues (scorer_base_train.pkl),
        as the app's own "train" job learns them (judge.train_and_score)
        -> <out.json>          the trees, cut-offs, symbols
           parity_scores.bin   Python's score per sound of parity.json (float64)

Each tree is a list of nodes: a leaf is [value]; a split is
[feature, threshold, left, right, missing goes left, category set or -1].
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, r"C:/Users/msicu/quran-qari")
from quran_qari.decoder.constrained import SYMBOLS                 # noqa: E402
from quran_qari.eval import duration, judge                        # noqa: E402


def main(out):
    train = pickle.loads((HERE / "scorer_base_train.pkl").read_bytes())["per_clip"]
    exam = pickle.loads((HERE / "scorer_base_test.pkl").read_bytes())["per_clip"]
    clf, res = judge.train_and_score(train, exam)
    k75 = list(judge.TARGETS).index(0.75)
    c = res["weights"]["cards"][k75]
    print(f"exam: position AUC {res['weights']['position_auc']:.3f}, at 75%: precision "
          f"{c['precision']:.1%} recall {c['recall']:.1%} F1 {c['f1']:.3f} "
          f"clean passed {c['clean_pass_rate']:.1%}", flush=True)

    # The trees do not read the 27 clues as given: scikit-learn puts the
    # category column (the sound) first, renumbered 0.. in the order of the
    # sounds seen while learning (another sound: missing), then the rest.
    pre = clf._preprocessor
    where = pre._transformer_to_input_indices
    columns = [int(i) for i in where["encoder"]] + [int(i) for i in where["numerical"]]
    enc = pre.named_transformers_["encoder"]
    categories = {str(j): [float(v) for v in enc.categories_[j]] for j in range(len(where["encoder"]))}
    d = json.loads((HERE / "parity.json").read_text(encoding="utf-8"))
    X = np.vstack([np.asarray(c_["features"], float) for c_ in d["clips"]])
    mine = X[:, columns].copy()
    for j, cats in categories.items():
        j = int(j)
        lookup = {v: k for k, v in enumerate(cats)}
        mine[:, j] = [lookup.get(float(v), np.nan) for v in X[:, columns[j]]]
    theirs = pre.transform(X)
    assert np.array_equal(mine, theirs, equal_nan=True), "column remapping not understood"

    known, f_idx = clf._bin_mapper.make_known_categories_bitsets()
    cats = [int(i) for i in np.flatnonzero(clf._bin_mapper.is_categorical_)]
    trees, cat_sets = [], []
    for preds in clf._predictors:
        p = preds[0]
        nodes = []
        for nd in p.nodes:
            if nd["is_leaf"]:
                nodes.append([float(nd["value"])])
                continue
            cat = -1
            if nd["is_categorical"]:
                cat = len(cat_sets)
                cat_sets.append([int(x) for x in p.raw_left_cat_bitsets[nd["bitset_idx"]]])
            nodes.append([int(nd["feature_idx"]), float(nd["num_threshold"]),
                          int(nd["left"]), int(nd["right"]), int(nd["missing_go_to_left"]), cat])
        trees.append(nodes)
    blob = {
        "about": "Qari Al-Quran letter weights for amk_v18_int8: one mistake score per sound, "
                 "learned from hand-checked learner recordings",
        "model": "amk-qari-quran-v18-int8.onnx",
        "features_version": judge.FEATURES_VERSION,
        "symbols": list(SYMBOLS),
        # What scorer.js needs besides the trees: the model's vocab (blank
        # first) and the ghunnah / madd duration norms.
        "vocab": ["<blank>", *SYMBOLS],
        "norms": duration.load_norms(),
        "baseline": float(np.ravel(clf._baseline_prediction)[0]),
        "cutoffs": {k: float(v) for k, v in clf.thresholds_.items()},
        "strictness": judge.STRICTNESS,
        # The trees' input j is clue `columns[j]`; a category input is the
        # clue's place in `categories[j]` (missing when not there).
        "columns": columns,
        "categories": categories,
        # Categories seen while learning, per categorical input (as placed).
        "known": {str(f): [int(x) for x in known[f_idx[f]]] for f in cats},
        "category_sets": cat_sets,
        "trees": trees,
        "train_clips": len(train),
        "train_wrong": sum(1 for c_ in train if any(c_["human"])),
    }
    Path(out).write_text(json.dumps(blob, separators=(",", ":")), encoding="utf-8")
    print(f"{out}: {len(trees)} trees, {sum(len(t) for t in trees)} nodes, "
          f"{len(cat_sets)} category splits, {Path(out).stat().st_size / 1e6:.2f} MB", flush=True)

    p = clf.predict_proba(X)[:, 1].astype(np.float64)
    (HERE / "parity_scores.bin").write_bytes(p.tobytes())
    print(f"parity_scores.bin: {len(p)} sounds", flush=True)
    (HERE / "parity_card.json").write_text(json.dumps(c), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
