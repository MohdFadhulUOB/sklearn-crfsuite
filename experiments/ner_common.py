"""Shared data loading, feature extraction and scoring for the Tier 1 experiments.

Data split (fixed, same for every model):
  train = esp.train, dev = esp.testa (feature design + c1/c2 tuning only),
  test  = esp.testb (used once, for the final numbers).
"""
import os
import re

import nltk

nltk.download("conll2002", quiet=True)


def load(split):
    return list(nltk.corpus.conll2002.iob_sents(split))


def sent2labels(sent):
    return [label for _, _, label in sent]


# ---------------------------------------------------------------- baseline features
def baseline_word2features(sent, i):
    """Exactly the features from docs/CoNLL2002.ipynb (unchanged)."""
    word, postag = sent[i][0], sent[i][1]
    f = {
        "bias": 1.0,
        "word.lower()": word.lower(),
        "word[-3:]": word[-3:],
        "word[-2:]": word[-2:],
        "word.isupper()": word.isupper(),
        "word.istitle()": word.istitle(),
        "word.isdigit()": word.isdigit(),
        "postag": postag,
        "postag[:2]": postag[:2],
    }
    if i > 0:
        w1, p1 = sent[i - 1][0], sent[i - 1][1]
        f.update({"-1:word.lower()": w1.lower(), "-1:word.istitle()": w1.istitle(),
                  "-1:word.isupper()": w1.isupper(), "-1:postag": p1, "-1:postag[:2]": p1[:2]})
    else:
        f["BOS"] = True
    if i < len(sent) - 1:
        w1, p1 = sent[i + 1][0], sent[i + 1][1]
        f.update({"+1:word.lower()": w1.lower(), "+1:word.istitle()": w1.istitle(),
                  "+1:word.isupper()": w1.isupper(), "+1:postag": p1, "+1:postag[:2]": p1[:2]})
    else:
        f["EOS"] = True
    return f


# ---------------------------------------------------------------- improved features
def word_shape(word):
    """'Madrid' -> 'Xxxxxx', 'EE.UU.' -> 'XX.XX.', '1998' -> 'dddd'."""
    s = re.sub("[A-ZÁÉÍÓÚÑÜ]", "X", word)
    s = re.sub("[a-záéíóúñü]", "x", s)
    return re.sub("[0-9]", "d", s)


def short_shape(word):
    """Collapse repeats: 'Xxxxxx' -> 'Xx', 'dddd' -> 'd'."""
    return re.sub(r"(.)\1+", r"\1", word_shape(word))


# Hand-written Spanish cue words (not taken from the training labels, so no leakage).
CUE_PER = {"sr.", "sra.", "señor", "señora", "don", "doña", "presidente", "ministro",
           "ministra", "alcalde", "rey", "dr.", "doctor", "general", "secretario", "juez"}
CUE_LOC = {"en", "de", "calle", "avenida", "plaza", "río", "provincia", "ciudad",
           "región", "país", "localidad", "municipio", "hacia", "desde"}
CUE_ORG = {"s.a.", "s.l.", "partido", "universidad", "banco", "ministerio", "club",
           "asociación", "federación", "empresa", "grupo", "fundación", "consejo", "comisión"}


def _token_feats(word, postag, prefix):
    return {
        prefix + "word.lower()": word.lower(),
        prefix + "word.istitle()": word.istitle(),
        prefix + "word.isupper()": word.isupper(),
        prefix + "shape": short_shape(word),
        prefix + "postag": postag,
        prefix + "postag[:2]": postag[:2],
    }


def improved_word2features(sent, i, window=2, affixes=True, shape=True, cues=True):
    word, postag = sent[i][0], sent[i][1]
    lw = word.lower()
    f = {
        "bias": 1.0,
        "word.lower()": lw,
        "word.isupper()": word.isupper(),
        "word.istitle()": word.istitle(),
        "word.isdigit()": word.isdigit(),
        "postag": postag,
        "postag[:2]": postag[:2],
        "word[-3:]": word[-3:],
        "word[-2:]": word[-2:],
    }
    if affixes:
        for k in (1, 2, 3, 4):
            f["prefix%d" % k] = lw[:k]
            f["suffix%d" % k] = lw[-k:]
    if shape:
        f.update({
            "shape": word_shape(word),
            "short_shape": short_shape(word),
            "has_hyphen": "-" in word,
            "has_digit": any(c.isdigit() for c in word),
            "has_dot": "." in word,
            "len<=3": len(word) <= 3,
            "first_in_sent": i == 0,
            # inside quotes is a strong MISC cue (titles of works, events)
            "inside_quotes": sum(1 for t in sent[:i] if t[0] in ('"', '«', '»')) % 2 == 1,
        })
    for off in range(1, window + 1):
        for sign, j in (("-", i - off), ("+", i + off)):
            if 0 <= j < len(sent):
                f.update(_token_feats(sent[j][0], sent[j][1], "%s%d:" % (sign, off)))
            elif off == 1:
                f["BOS" if sign == "-" else "EOS"] = True
    # word bigrams around the token
    if i > 0:
        f["-1|0:bigram"] = sent[i - 1][0].lower() + "|" + lw
    if i < len(sent) - 1:
        f["0|+1:bigram"] = lw + "|" + sent[i + 1][0].lower()
    if cues and i > 0:
        prev = sent[i - 1][0].lower()
        f["-1:cue_per"] = prev in CUE_PER
        f["-1:cue_loc"] = prev in CUE_LOC
        f["-1:cue_org"] = prev in CUE_ORG
        if i > 1:
            prev2 = sent[i - 2][0].lower()
            f["-2:cue_org"] = prev2 in CUE_ORG
    return f


def sent2features(sent, fn, **kw):
    return [fn(sent, i, **kw) for i in range(len(sent))]


# ---------------------------------------------------------------- scoring
def entities(tags):
    """IOB2 tags -> set of (start, end, type) spans (CoNLL convention; stray I- starts a span)."""
    spans, start, typ = set(), None, None
    for k, t in enumerate(list(tags) + ["O"]):
        if t == "O" or t.startswith("B-") or (t.startswith("I-") and t[2:] != typ):
            if start is not None:
                spans.add((start, k, typ))
                start, typ = None, None
            if t != "O":
                start, typ = k, t[2:]
    return spans


def entity_prf(y_true, y_pred):
    """Entity-level (exact span match) precision/recall/F1, per type and micro-average.
    This is the official CoNLL metric (conlleval)."""
    from collections import Counter
    tp, np_, nt = Counter(), Counter(), Counter()
    for s, (yt, yp) in enumerate(zip(y_true, y_pred)):
        gt, pr = entities(yt), entities(yp)
        for e in gt:
            nt[e[2]] += 1
        for e in pr:
            np_[e[2]] += 1
        for e in gt & pr:
            tp[e[2]] += 1
    out = {}
    for typ in sorted(set(nt) | set(np_)) + ["micro"]:
        t = sum(tp.values()) if typ == "micro" else tp[typ]
        p_ = sum(np_.values()) if typ == "micro" else np_[typ]
        g = sum(nt.values()) if typ == "micro" else nt[typ]
        P = t / p_ if p_ else 0.0
        R = t / g if g else 0.0
        F = 2 * P * R / (P + R) if P + R else 0.0
        out[typ] = (P, R, F, g)
    return out
