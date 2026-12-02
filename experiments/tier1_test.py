"""Tier 1, step 3: the ONE final evaluation on esp.testb.

Trains on esp.train:
  - CRF baseline   (tutorial features, c1=c2=0.1)
  - CRF improved   (feature set + c1/c2 chosen on esp.testa, read from logs/tier1/tier1_best_config.json)
and reads the HMM results from logs/tier1/hmm_results.json (run hmm_baseline.py first).
Writes logs/tier1/tier1_test_results.md with token-level and entity-level tables.
"""
import json
import os
import platform
import sys
from collections import Counter

import nltk
import sklearn
import sklearn_crfsuite
from sklearn.metrics import precision_recall_fscore_support as prfs
from sklearn_crfsuite import metrics

import ner_common as nc
from tier1_dev import FEATURE_SETS

LOGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", "tier1")
best = json.load(open(os.path.join(LOGDIR, "tier1_best_config.json")))
hmm = json.load(open(os.path.join(LOGDIR, "hmm_results.json")))

train = nc.load("esp.train")
test = nc.load("esp.testb")
y_train = [nc.sent2labels(s) for s in train]
y_test = [nc.sent2labels(s) for s in test]
LABELS = ["B-LOC", "I-LOC", "B-MISC", "I-MISC", "B-ORG", "I-ORG", "B-PER", "I-PER"]
TYPES = ["LOC", "MISC", "ORG", "PER"]


def fit_predict(feat_name, c1, c2):
    fn, kw = FEATURE_SETS[feat_name]
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=100,
                               all_possible_transitions=True)
    crf.fit([nc.sent2features(s, fn, **kw) for s in train], y_train)
    return crf, crf.predict([nc.sent2features(s, fn, **kw) for s in test])


def error_types(gold, pred):
    """Classify each gold entity: correct / wrong type (same span) / boundary error / missed."""
    c = Counter()
    for g, p in zip(gold, pred):
        ge, pe = nc.entities(g), nc.entities(p)
        for (s, e, t) in ge:
            if (s, e, t) in pe:
                c["correct"] += 1
            elif any(ps == s and pe_ == e for ps, pe_, _ in pe):
                c["wrong type"] += 1
            elif any(ps < e and s < pe_ for ps, pe_, _ in pe):
                c["boundary"] += 1
            else:
                c["missed"] += 1
        c["spurious"] += sum(1 for (s, e, _) in pe if not any(gs < e and s < ge_ for gs, ge_, _ in ge))
    return c


models = {}
_, p = fit_predict("baseline", 0.1, 0.1)
models["CRF baseline"] = p
crf_best, p = fit_predict(best["features"], best["c1"], best["c2"])
models["CRF improved"] = p

rows = {}
for name, pred in models.items():
    flat_t = [t for s in y_test for t in s]
    flat_p = [t for s in pred for t in s]
    P, R, F, _ = prfs(flat_t, flat_p, labels=LABELS, zero_division=0)
    rows[name] = {
        "token": {l: F[i] for i, l in enumerate(LABELS)},
        "token_weighted_f1": metrics.flat_f1_score(y_test, pred, average="weighted", labels=LABELS),
        "entity": nc.entity_prf(y_test, pred),
        "errors": error_types(y_test, pred),
    }

hv = hmm["chosen_on_dev"]
L = []
L.append("# Tier 1 results on esp.testb (evaluated once)\n")
L.append("python %s | %s | scikit-learn %s | nltk %s | sklearn-crfsuite 0.5.0\n" % (
    sys.version.split()[0], platform.platform(), sklearn.__version__, nltk.__version__))
L.append("Improved CRF config (chosen on esp.testa): features=`%s`, c1=%s, c2=%s\n" % (
    best["features"], best["c1"], best["c2"]))
L.append("HMM variant (chosen on esp.testa): `%s`\n" % hv)

L.append("\n## Entity-level F1 (exact span match, CoNLL metric)\n")
L.append("| Model | LOC | MISC | ORG | PER | Micro P | Micro R | **Micro F1** |")
L.append("|---|---|---|---|---|---|---|---|")
for name in ("hmm",) + tuple(models):
    if name == "hmm":
        ent = hmm[hv]["test"]
        label = "HMM (%s)" % hv
    else:
        ent, label = rows[name]["entity"], name
    L.append("| %s | %s | %.4f | %.4f | **%.4f** |" % (
        label, " | ".join("%.4f" % ent[t][2] for t in TYPES), ent["micro"][0], ent["micro"][1], ent["micro"][2]))

L.append("\n## Token-level F1 per label (the tutorial's metric)\n")
L.append("| Model | " + " | ".join(LABELS) + " | **Weighted F1** |")
L.append("|---|" + "---|" * (len(LABELS) + 1))
for name in models:
    r = rows[name]
    L.append("| %s | %s | **%.4f** |" % (name, " | ".join("%.4f" % r["token"][l] for l in LABELS), r["token_weighted_f1"]))
ht = hmm[hv]["test"]
L.append("| HMM (%s) | %s | **%.4f** |" % (hv, " | ".join("%.4f" % ht["token_f1"][l] for l in LABELS), ht["token_weighted_f1"]))

L.append("\n## Entity error breakdown (gold entities, plus spurious predictions)\n")
L.append("| Model | correct | wrong type | boundary | missed | spurious |")
L.append("|---|---|---|---|---|---|")
for name in models:
    e = rows[name]["errors"]
    L.append("| %s | %d | %d | %d | %d | %d |" % (name, e["correct"], e["wrong type"], e["boundary"], e["missed"], e["spurious"]))

L.append("\n## Strongest state features of the improved CRF\n")
st = Counter(crf_best.state_features_).most_common(15)
L.append("| weight | feature | label |\n|---|---|---|")
for (attr, lab), w in st:
    L.append("| %.3f | `%s` | %s |" % (w, attr, lab))

out = "\n".join(L) + "\n"
open(os.path.join(LOGDIR, "tier1_test_results.md"), "w").write(out)
print(out)
