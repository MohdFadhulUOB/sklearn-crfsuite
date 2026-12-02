"""Entity-level error analysis of the improved CRF (and baseline) on esp.testb.

Uses the config in logs/tier1/tier1_best_config.json (chosen on esp.testa).
Writes logs/tier1/error_analysis.json, error_examples.txt and error_cases_improved.json
(every error case: sentence index, gold span, predicted spans).
Each gold entity is classified as:
  correct      same span, same type
  type:X->Y    same span, wrong type
  boundary     overlaps a predicted entity but the span differs
               (sub-kinds: too_short, too_long, shifted; plus whether the type also differs)
  missed       no predicted entity overlaps it
Each predicted entity that overlaps no gold entity is 'spurious'.
"""
import json
import os
import random
from collections import Counter, defaultdict

import sklearn_crfsuite

import ner_common as nc
from tier1_dev import FEATURE_SETS

LOGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", "tier1")
best = json.load(open(os.path.join(LOGDIR, "tier1_best_config.json")))
train = nc.load("esp.train")
test = nc.load("esp.testb")
y_train = [nc.sent2labels(s) for s in train]
y_test = [nc.sent2labels(s) for s in test]
TYPES = ["LOC", "MISC", "ORG", "PER"]


def predict(feat, c1, c2):
    fn, kw = FEATURE_SETS[feat]
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=100,
                               all_possible_transitions=True)
    crf.fit([nc.sent2features(s, fn, **kw) for s in train], y_train)
    return crf.predict([nc.sent2features(s, fn, **kw) for s in test])


def analyse(pred):
    conf = defaultdict(Counter)        # gold type -> outcome
    spurious = Counter()
    bdetail = Counter()
    cases = defaultdict(list)          # outcome key -> list of (sent idx, gold span, pred spans)
    for k, (g, p) in enumerate(zip(y_test, pred)):
        ge, pe = nc.entities(g), nc.entities(p)
        for (s, e, t) in sorted(ge):
            over = [x for x in pe if x[0] < e and s < x[1]]
            same = [x for x in over if x[0] == s and x[1] == e]
            if same:
                key = t if same[0][2] == t else same[0][2]
                conf[t][key] += 1
                if key != t:
                    cases["%s->%s" % (t, key)].append((k, (s, e, t), same))
            elif over:
                conf[t]["boundary"] += 1
                ps, pe_ = min(x[0] for x in over), max(x[1] for x in over)
                kind = ("too_long" if ps <= s and pe_ >= e else
                        "too_short" if ps >= s and pe_ <= e else "shifted")
                if len(over) > 1:
                    kind = "split"
                tsame = all(x[2] == t for x in over)
                bdetail[(t, kind, "same type" if tsame else "type also wrong")] += 1
                cases["%s boundary %s" % (t, kind)].append((k, (s, e, t), over))
            else:
                conf[t]["missed"] += 1
                cases["%s missed" % t].append((k, (s, e, t), []))
        for x in pe:
            if not any(y[0] < x[1] and x[0] < y[1] for y in ge):
                spurious[x[2]] += 1
                cases["spurious %s" % x[2]].append((k, None, [x]))
    return conf, spurious, bdetail, cases


def render(k, gold, preds, width=12):
    toks = [w for w, _, _ in test[k]]
    marks = [gold] if gold else []
    lo = min([m[0] for m in marks + preds]) - width
    hi = max([m[1] for m in marks + preds]) + width
    out = []
    for i in range(max(0, lo), min(len(toks), hi)):
        for (s, e, t) in preds:
            if i == s:
                out.append("{")
        if gold and i == gold[0]:
            out.append("[")
        out.append(toks[i])
        if gold and i == gold[1] - 1:
            out.append("]" + gold[2])
        for (s, e, t) in preds:
            if i == e - 1:
                out.append("}" + t)
    return ("... " if lo > 0 else "") + " ".join(out) + (" ..." if hi < len(toks) else "")


if __name__ == "__main__":
    pred = predict(best["features"], best["c1"], best["c2"])
    base = predict("baseline", 0.1, 0.1)
    res = {}
    for name, p in (("improved", pred), ("baseline", base)):
        conf, spur, bd, cases = analyse(p)
        res[name] = {"confusion": {t: dict(conf[t]) for t in TYPES}, "spurious": dict(spur),
                     "boundary_detail": [[*k, v] for k, v in sorted(bd.items(), key=lambda x: -x[1])],
                     "case_counts": {k: len(v) for k, v in sorted(cases.items(), key=lambda x: -len(x[1]))}}
        if name == "improved":
            rng = random.Random(0)   # fixed seed so the examples are reproducible
            lines = ["Gold entity in [ ]TYPE, prediction in { }TYPE. Improved CRF on esp.testb.\n"]
            for key, lst in sorted(cases.items(), key=lambda x: -len(x[1])):
                lines.append("== %s (%d) ==" % (key, len(lst)))
                for k, g, ps in rng.sample(lst, min(5, len(lst))):
                    lines.append("  sent %d: %s" % (k, render(k, g, ps)))
                lines.append("")
            open(os.path.join(LOGDIR, "error_examples.txt"), "w").write("\n".join(lines))
            json.dump({k: [[i, g, ps] for i, g, ps in v] for k, v in cases.items()},
                      open(os.path.join(LOGDIR, "error_cases_improved.json"), "w"))
    json.dump(res, open(os.path.join(LOGDIR, "error_analysis.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
