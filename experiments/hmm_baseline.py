"""Tier 1, step 2: first-order HMM baseline (nltk HiddenMarkovModelTagger), same split.

Two variants, both supervised MLE with Lidstone(0.1) smoothing (nltk default):
  hmm_word   : observation = the word as written
  hmm_shape  : words seen <= 1 time in train (and all unseen words) are replaced by
               an UNK class built from their shape, e.g. 'UNK_Xx', 'UNK_d'. This is the
               usual way to give an HMM some handle on unknown capitalised words.
The variant is chosen on esp.testa; both are reported on esp.testb for transparency.
"""
import json
import os
from collections import Counter

from nltk.tag.hmm import HiddenMarkovModelTagger
from sklearn_crfsuite import metrics

import ner_common as nc

LOGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", "tier1")
os.makedirs(LOGDIR, exist_ok=True)

train = nc.load("esp.train")
dev = nc.load("esp.testa")
test = nc.load("esp.testb")
counts = Counter(w for s in train for w, _, _ in s)


def obs(word, variant):
    if variant == "hmm_word":
        return word
    return word if counts[word] > 1 else "UNK_" + nc.short_shape(word)


def evaluate(hmm, sents, variant):
    gold = [nc.sent2labels(s) for s in sents]
    pred = [[t for _, t in hmm.tag([obs(w, variant) for w, _, _ in s])] for s in sents]
    labels = sorted({l for g in gold for l in g if l != "O"})
    out = {"token_weighted_f1": metrics.flat_f1_score(gold, pred, average="weighted", labels=labels),
           "token_f1": dict(zip(labels, metrics.flat_f1_score(gold, pred, average=None, labels=labels)))}
    ent = nc.entity_prf(gold, pred)
    out.update({k: list(v) for k, v in ent.items()})
    return out, gold, pred


if __name__ == "__main__":
    results = {}
    for variant in ("hmm_word", "hmm_shape"):
        data = [[(obs(w, variant), t) for w, _, t in s] for s in train]
        hmm = HiddenMarkovModelTagger.train(data)
        results[variant] = {"dev": evaluate(hmm, dev, variant)[0],
                            "test": evaluate(hmm, test, variant)[0]}
        print(variant, "dev entity micro F1 = %.4f" % results[variant]["dev"]["micro"][2],
              "| test = %.4f" % results[variant]["test"]["micro"][2])
    chosen = max(results, key=lambda v: results[v]["dev"]["micro"][2])
    results["chosen_on_dev"] = chosen
    with open(os.path.join(LOGDIR, "hmm_results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print("chosen on dev:", chosen)
