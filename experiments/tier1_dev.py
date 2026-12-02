"""Tier 1, step 1: feature ablation and c1/c2 grid search on the DEV set (esp.testa).

esp.testb is NOT touched here. Output: logs/tier1/tier1_dev_*.tsv and the best config.
CRF training with L-BFGS is deterministic, so a single run per config is enough.
"""
import itertools
import json
import os
from multiprocessing import Pool

import sklearn_crfsuite
from sklearn_crfsuite import metrics

import ner_common as nc

LOGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", "tier1")
os.makedirs(LOGDIR, exist_ok=True)

train = nc.load("esp.train")
dev = nc.load("esp.testa")
y_train = [nc.sent2labels(s) for s in train]
y_dev = [nc.sent2labels(s) for s in dev]

# Cumulative feature sets: each row adds one group on top of the previous one.
FEATURE_SETS = {
    "baseline":              (nc.baseline_word2features, {}),
    "+affixes":              (nc.improved_word2features, dict(window=1, affixes=True, shape=False, cues=False)),
    "+affixes+shape":        (nc.improved_word2features, dict(window=1, affixes=True, shape=True, cues=False)),
    "+affixes+shape+win2":   (nc.improved_word2features, dict(window=2, affixes=True, shape=True, cues=False)),
    "full(+cues)":           (nc.improved_word2features, dict(window=2, affixes=True, shape=True, cues=True)),
}


def run(args):
    name, c1, c2 = args
    fn, kw = FEATURE_SETS[name]
    X_tr = [nc.sent2features(s, fn, **kw) for s in train]
    X_dv = [nc.sent2features(s, fn, **kw) for s in dev]
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=100,
                               all_possible_transitions=True)
    crf.fit(X_tr, y_train)
    pred = crf.predict(X_dv)
    labels = [l for l in crf.classes_ if l != "O"]
    wf1 = metrics.flat_f1_score(y_dev, pred, average="weighted", labels=labels)
    ent = nc.entity_prf(y_dev, pred)
    return dict(features=name, c1=c1, c2=c2, token_weighted_f1=wf1,
                entity_micro_f1=ent["micro"][2],
                **{"F1_" + t: ent[t][2] for t in ("LOC", "MISC", "ORG", "PER")})


def show(rows, path):
    keys = list(rows[0])
    with open(path, "w") as fh:
        fh.write("\t".join(keys) + "\n")
        for r in rows:
            fh.write("\t".join("%.4f" % v if isinstance(v, float) else str(v) for v in r.values()) + "\n")
    print(open(path).read())


if __name__ == "__main__":
    with Pool(4) as pool:
        # 1) ablation at the tutorial's c1=c2=0.1
        abl_path = os.path.join(LOGDIR, "tier1_dev_ablation.tsv")
        if os.path.exists(abl_path):  # resume: ablation already logged
            import csv
            abl = [dict(r, entity_micro_f1=float(r["entity_micro_f1"]))
                   for r in csv.DictReader(open(abl_path), delimiter="\t")]
        else:
            abl = pool.map(run, [(n, 0.1, 0.1) for n in FEATURE_SETS])
            show(abl, abl_path)
        best_feats = max(abl, key=lambda r: r["entity_micro_f1"])["features"]
        print("best feature set on dev:", best_feats, flush=True)
        # 2) c1/c2 grid for the best feature set
        grid = list(itertools.product([0.0, 0.05, 0.1, 0.3], [0.01, 0.05, 0.1, 0.3]))
        res = pool.map(run, [(best_feats, c1, c2) for c1, c2 in grid])
    res.sort(key=lambda r: -r["entity_micro_f1"])
    show(res, os.path.join(LOGDIR, "tier1_dev_grid.tsv"))
    best = res[0]
    with open(os.path.join(LOGDIR, "tier1_best_config.json"), "w") as fh:
        json.dump({"features": best["features"], "c1": best["c1"], "c2": best["c2"],
                   "selected_on": "esp.testa entity micro F1"}, fh, indent=2)
    print("BEST on dev:", best)
