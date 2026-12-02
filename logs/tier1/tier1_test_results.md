# Tier 1 results on esp.testb (evaluated once)

python 3.13.18 | Linux-6.18.44-fc-v1098-x86_64-with-glibc2.39 | scikit-learn 1.9.1 | nltk 3.10.4 | sklearn-crfsuite 0.5.0

Improved CRF config (chosen on esp.testa): features=`+affixes+shape+win2`, c1=0.1, c2=0.05

HMM variant (chosen on esp.testa): `hmm_shape`


## Entity-level F1 (exact span match, CoNLL metric)

| Model | LOC | MISC | ORG | PER | Micro P | Micro R | **Micro F1** |
|---|---|---|---|---|---|---|---|
| HMM (hmm_shape) | 0.6752 | 0.4591 | 0.7328 | 0.7892 | 0.7518 | 0.6614 | **0.7037** |
| CRF baseline | 0.7910 | 0.5728 | 0.7879 | 0.8613 | 0.7902 | 0.7820 | **0.7860** |
| CRF improved | 0.7896 | 0.5777 | 0.8036 | 0.8833 | 0.8014 | 0.7935 | **0.7974** |

## Token-level F1 per label (the tutorial's metric)

| Model | B-LOC | I-LOC | B-MISC | I-MISC | B-ORG | I-ORG | B-PER | I-PER | **Weighted F1** |
|---|---|---|---|---|---|---|---|---|---|
| CRF baseline | 0.7966 | 0.6624 | 0.6401 | 0.6394 | 0.8196 | 0.8177 | 0.8667 | 0.9172 | **0.7965** |
| CRF improved | 0.7972 | 0.6947 | 0.6159 | 0.7141 | 0.8314 | 0.8422 | 0.8886 | 0.9135 | **0.8130** |
| HMM (hmm_shape) | 0.6901 | 0.6482 | 0.5401 | 0.5075 | 0.7909 | 0.7704 | 0.8091 | 0.8882 | **0.7349** |

## Entity error breakdown (gold entities, plus spurious predictions)

| Model | correct | wrong type | boundary | missed | spurious |
|---|---|---|---|---|---|
| CRF baseline | 2783 | 495 | 209 | 72 | 45 |
| CRF improved | 2824 | 485 | 187 | 63 | 38 |

## Strongest state features of the improved CRF

| weight | feature | label |
|---|---|---|
| 5.088 | `short_shape:x-x` | O |
| 4.169 | `-1|0:bigram:el|madrid` | B-ORG |
| 4.135 | `-1:word.lower():según` | B-PER |
| 4.073 | `short_shape:d.d` | O |
| 3.773 | `+2:word.lower():financia` | B-LOC |
| 3.751 | `-1|0:bigram:"|desayuno` | O |
| 3.729 | `+2:shape:.d` | B-LOC |
| 3.693 | `0|+1:bigram:cardiosaludable|"` | O |
| 3.652 | `+1:shape:d,d` | I-MISC |
| 3.605 | `short_shape:x` | O |
| 3.597 | `+2:word.lower():23` | B-LOC |
| 3.519 | `-1:word.lower():cantabria` | B-LOC |
| 3.473 | `-1|0:bigram:"|de` | O |
| 3.360 | `+2:word.lower():david` | I-ORG |
| 3.350 | `+2:word.lower():25` | B-LOC |
