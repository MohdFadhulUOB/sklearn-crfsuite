# Tier 1: improved CRF features + HMM baseline (CoNLL-2002 Spanish)

## How to run (from the repo root, same environment as `experiments/baseline.py`)

```bash
cd experiments
python tier1_dev.py      # feature ablation + c1/c2 grid on esp.testa (~10 min on 4 cores)
python hmm_baseline.py   # HMM baseline, ~20 s
python tier1_test.py     # ONE final evaluation on esp.testb (~2 min)
```

Outputs go to `logs/tier1/` (repo root, next to `logs/baseline.txt`):
`tier1_dev_ablation.tsv`, `tier1_dev_grid.tsv`, `tier1_best_config.json`,
`hmm_results.json`, `tier1_test_results.md` (all tables below come from these files).

## Protocol (same for every model)

- Train on `esp.train` (8,323 sentences). Dev = `esp.testa` (1,915), test = `esp.testb` (1,517), via `nltk.corpus.conll2002`.
- All design choices (feature groups, c1/c2, HMM variant) were made on `esp.testa` only. `esp.testb` was used once, at the end.
- CRF: L-BFGS, `max_iterations=100`, `all_possible_transitions=True` (same as the tutorial). Training is deterministic, so one run per config; there is no random seed to fix.
- Metrics: entity-level exact-match P/R/F1 (the official CoNLL metric, `ner_common.entity_prf`) and the tutorial's token-level weighted F1 without `O`.

## Final results on esp.testb

Entity-level F1:

| Model | LOC | MISC | ORG | PER | Micro P | Micro R | Micro F1 |
|---|---|---|---|---|---|---|---|
| HMM (word + UNK shape classes) | 0.6752 | 0.4591 | 0.7328 | 0.7892 | 0.7518 | 0.6614 | 0.7037 |
| CRF baseline (tutorial) | 0.7910 | 0.5728 | 0.7879 | 0.8613 | 0.7902 | 0.7820 | 0.7860 |
| CRF improved | 0.7896 | 0.5777 | 0.8036 | 0.8833 | 0.8014 | 0.7935 | **0.7974** |

Token-level F1 (tutorial metric):

| Model | B-LOC | I-LOC | B-MISC | I-MISC | B-ORG | I-ORG | B-PER | I-PER | Weighted F1 |
|---|---|---|---|---|---|---|---|---|---|
| HMM | 0.6901 | 0.6482 | 0.5401 | 0.5075 | 0.7909 | 0.7704 | 0.8091 | 0.8882 | 0.7349 |
| CRF baseline | 0.7966 | 0.6624 | 0.6401 | 0.6394 | 0.8196 | 0.8177 | 0.8667 | 0.9172 | 0.7965 |
| CRF improved | 0.7972 | 0.6947 | 0.6159 | 0.7141 | 0.8314 | 0.8422 | 0.8886 | 0.9135 | **0.8130** |

The CRF baseline row reproduces `baseline.py` exactly (0.7965), so the before/after comparison uses the same pipeline.

## Dev-set evidence (esp.testa), entity micro F1

Feature ablation at c1 = c2 = 0.1 (each row adds one group):

| Feature set | Entity micro F1 | Change |
|---|---|---|
| baseline | 0.7363 | |
| + prefixes/suffixes 1–4 | 0.7470 | +1.07 |
| + word shape, hyphen/digit/dot, short word, sentence start, inside quotes | 0.7459 | −0.11 |
| + context window ±2 and word bigrams | 0.7487 | +0.28 |
| + hand-written cue words (Sr., calle, S.A., ...) | 0.7477 | −0.10 (not kept) |

c1/c2 grid (16 points) on the chosen set: every setting with c1 > 0 lands between 0.742 and 0.749, so tuning barely matters. Pure L2 (c1 = 0) is clearly worse (0.719–0.730). Chosen: c1 = 0.1, c2 = 0.05 (0.7493, only +0.06 over the default).

HMM variant: plain words 0.6152, words with rare/unknown words mapped to shape classes 0.6331 (chosen).

## Findings to use in the report (write the prose yourselves)

1. Improved CRF vs baseline on testb: entity micro F1 +1.14 points (0.786 → 0.797), token weighted F1 +1.65 (0.797 → 0.813).
2. Most of the gain on dev comes from prefix/suffix features. Shape features and cue words did not help on their own; the cue list was dropped (negative result worth reporting).
3. Gains are uneven: PER +2.2 and ORG +1.6 entity F1; LOC flat (−0.1); MISC only +0.5. MISC stays the weakest class (F1 0.58). I-LOC and I-MISC token F1 improve a lot (+3.2, +7.5), B-MISC drops (−2.4).
4. Regularisation: L1 matters (c1 = 0 loses about 2 points), but the exact values within the grid do not.
5. HMM is 8.2 points below the CRF baseline in entity F1, mainly from low recall (0.66 vs 0.78). It cannot use capitalisation, affixes or context except through the shape trick, which alone gave +2.4 points on test.
6. Errors (gold entities, improved CRF): 2,824 correct, 485 right span but wrong type, 187 boundary errors, 63 missed entirely, 38 spurious predictions. Most remaining errors are type confusions, not detection failures. Boundary errors fell from 209 to 187.
7. All models score lower on testa than on testb; this is a property of the corpus split, not of tuning.

## Limitations to mention

- One run per model (training is deterministic), so there is no seed variance, but the ~1 point gain is not yet tested for significance. A paired bootstrap on testb sentences would settle it.
- The grid was small (16 points) and only on the chosen feature set.
- The cue word list is short and hand-written; a real gazetteer might behave differently.
