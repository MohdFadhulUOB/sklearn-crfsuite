# Error analysis notes: improved CRF on esp.testb

Facts and structure only. Write the section in your own words.

- Source: `experiments/error_analysis.py` (rerun: `cd experiments && python error_analysis.py`, about 4 min)
- Logs: `logs/tier1/error_analysis.json` (counts), `error_examples.txt` (5 random examples per error kind, seed 0), `error_cases_improved.json` (every error case)
- Unit: one **gold entity** (exact span). 3,559 gold entities in testb.
- Notation in examples: `[ gold ]TYPE`, `{ prediction }TYPE`

## 1. Entity confusion matrix (improved CRF)

Rows = gold type. Columns = what the model did with that entity.

| Gold \ Predicted | LOC | MISC | ORG | PER | Boundary error | Missed | Total | Recall |
|---|---|---|---|---|---|---|---|---|
| **LOC** | **833** | 4 | 140 | 34 | 55 | 18 | 1,084 | 0.768 |
| **MISC** | 20 | **171** | 64 | 8 | 51 | 26 | 340 | 0.503 |
| **ORG** | 91 | 26 | **1,158** | 41 | 72 | 12 | 1,400 | 0.827 |
| **PER** | 28 | 2 | 27 | **662** | 9 | 7 | 735 | 0.901 |
| Spurious (no gold overlap) | 4 | 7 | 25 | 2 | | | 38 | |

Same matrix for the baseline CRF, to show what the new features changed:

| Gold \ Predicted | LOC | MISC | ORG | PER | Boundary | Missed |
|---|---|---|---|---|---|---|
| LOC | 844 | 6 | 131 | 35 | 59 | 9 |
| MISC | 18 | 173 | 57 | 9 | 52 | 31 |
| ORG | 99 | 20 | 1,120 | 55 | 84 | 22 |
| PER | 40 | 2 | 23 | 646 | 14 | 10 |
| Spurious | 5 | 7 | 31 | 2 | | |

- Changes from baseline to improved:
  - ORG: +38 correct. ORG→PER fell 55 → 41, boundary errors 84 → 72, missed 22 → 12
  - PER: +16 correct. PER→LOC fell 40 → 28
  - LOC: −11 correct. LOC→ORG rose 131 → 140, missed 9 → 18
  - MISC: −2 correct. MISC→ORG rose 57 → 64, missed 31 → 26

## 2. Type errors vs boundary errors (improved CRF)

| Error kind | Count | Share of 735 errors |
|---|---|---|
| Right span, wrong type | 485 | 66% |
| Boundary error (overlaps, span differs) | 187 | 25% |
| Missed entirely | 63 | 9% |
| Spurious (extra predicted entities) | 38 | n/a |

Boundary errors by sub-kind:

| Gold type | Too long | Too short | Split into 2+ | Shifted |
|---|---|---|---|---|
| LOC | 31 (23 also wrong type) | 17 | 7 | 0 |
| MISC | 12 | 34 (27 involve quote marks) | 2 | 3 |
| ORG | 37 (29 same type) | 15 | 18 (12 also wrong type) | 2 |
| PER | 4 | 3 | 2 | 0 |

Other checks:

- Most type errors are on **one-word entities**:
  - LOC→ORG: 127 of 140
  - ORG→LOC: 73 of 91
  - MISC→ORG: 50 of 64
  - PER→LOC: 24 of 28
  - PER→ORG: 20 of 27
- Sentence-initial entities are **not** a weak spot: 37 of 735 errors (5%), against 326 of 3,559 gold entities (9%)
- All-caps headline lines: only 11 sentences in testb, with 9 errors

## 3. Per entity type: top confusions with real examples

### LOC (recall 0.768)

- **LOC→ORG (140), the single biggest error**
  - 65 of the 140 are 3-letter country codes in sports results (ITA 24, ESP 10, USA 5, COL 5)
  - Annotation inconsistency:
    - In esp.train, `ITA` is B-ORG 4 times and B-LOC once; in testb it is B-LOC all 24 times
    - In esp.train, `ESP` is B-ORG 13 times and B-LOC 8 times; in testb it is B-LOC 11 times
  - Examples:
    - `Mary Pierce ( { [ FRA ]LOC }ORG , 1 ) - Germana di Natale ( ITA )` (sent 982)
    - `Steven De Jongh ( { [ HOL ]LOC }ORG - Rabobank ) m. t. 17 .` (sent 798)
    - `las fronteras de Israel , el Líbano y { [ Siria ]LOC }ORG` (sent 189)
    - `17 del { [ Baix Empordá ]LOC }ORG , 10 del Gironés` (sent 1241)
    - `en el { [ Hospital Clínico Universitario ]LOC }ORG` (sent 921): a building or an institution?
- **LOC→PER (34)**: rare place names that look like surnames
  - `en poblaciones como Villafranca , { [ Quintana ]LOC }PER y Puebla de la Calzada` (sent 1031)
  - `para Foixá , Parlavá , { [ Rupiá ]LOC }PER y Ultramort` (sent 1247)
  - `en la población de { [ Kalambani ]LOC }PER` (sent 1174)
- **LOC boundary, too long (31)**: the location is part of a longer ORG name
  - `{ Escuela Universitaria de Arquitectura Técnica de [ Extremadura ]LOC }ORG` (sent 141)
  - `El { Gran Consejo de Jefes de [ Fiyi ]LOC }ORG` (sent 1062)
- **LOC missed (18)**: 4 of the 5 sampled cases are all-caps headline lines
  - `[ LOCKERBIE ]LOC - JUICIO CHAVEZ PIDE AYUDA` (sent 1070)
  - `EEUU - [ ESPAÑA ]LOC TROPAS LEALES AL GOBIERNO` (sent 1054)

### MISC (recall 0.503, the weakest)

- **MISC→ORG (64)**: acronyms and abstract names
  - `VIH` 8 times: never seen in train
  - `la coinfección de leishmaniosis y { [ VIH ]MISC }ORG` (sent 702)
  - `el { [ Dax ]MISC }ORG pudo ganar fuerza` (sent 569): a stock index
  - `sus relaciones con { [ Occidente ]MISC }ORG` (sent 377)
  - `presentó hoy el { [ III Simposium ]MISC }ORG` (sent 484)
- **MISC boundary, too short (34)**: 27 of the 34 gold spans include quote marks that the prediction leaves out
  - `[ " { Oportunidades de negocios CAN-China }MISC " ]MISC` (sent 1508)
  - `se llamará { [ " Tarrés Serrat }MISC " ]MISC` (sent 101)
- **MISC missed (26)**: lowercase words or open-ended names
  - `La [ familia Segura ]MISC cuenta con establecimientos` (sent 1467)
  - `cumplimiento de la [ resolución 425 ]MISC` (sent 346)
  - `la página web [ " www.asramirez.org " ]MISC` (sent 664)
- **MISC→LOC (20)**: titles and museums
  - `la novela { [ El Perfume ]MISC }LOC` (sent 343)
  - `crear este { [ Museo de la Pastelería ]MISC }LOC` (sent 1468)

### ORG (recall 0.827)

- **ORG→LOC (91)**: metonymy, where a country or city stands for a team or government
  - `Chile` is gold ORG 7 times in testb (a sports team); in train it is mostly LOC (24 B-LOC, 5 B-ORG)
  - `posiciones de { [ Eritrea ]ORG }LOC en el frente central` (sent 924)
  - Cycling team names after a country code:
    - `Silvio Martinello ( ITA - { [ Polti ]ORG }LOC )` (sent 797)
    - `Serguey Honchar ( UCR - { [ Liquigas ]ORG }LOC )` (sent 820)
  - Italian companies in stock lists: `{ [ San Faustino ]ORG }LOC ( -2,75% )` (sent 1089)
- **ORG→PER (41)**: company names that look like person names
  - `banco { [ Goldman Sachs ]ORG }PER` (sent 869)
  - `{ [ Eni ]ORG }PER , Fiat , Finmeccanica` (sent 1091)
  - `equipos de baloncesto { [ Básquet Inca ]ORG }PER` (sent 407)
- **ORG boundary, too long (37)**: the "X de Y" pattern
  - `la { [ Comisaría Provincial ]ORG en Jefatura Superior de Policía }ORG` (sent 152)
  - `del diario { [ El País ]ORG Vicente Verdú }ORG` (sent 1423): ran into the person name
- **ORG split (18)**: the reverse problem, where "X de Y" is broken into two entities
  - `el { [ Celta }ORG de { Vigo ]ORG }LOC` (sent 1497)
  - `El { [ Ejército }ORG de { Sri Lanka ]ORG }LOC` (sent 1066)
- **Spurious ORG (25)**: sampled cases include the news-agency tag `EFE` in footer lines and capitalised common words (`Estado`, `Euros`, `Académicos`)

### PER (recall 0.901, the best)

- **PER→LOC (28) and PER→ORG (27)**: mostly a surname used alone (24 of 28 and 20 of 27 are one word), often a surname that is also a place
  - `discutió públicamente con { [ Luxemburgo ]PER }LOC` (sent 1368)
  - `ha indicado { [ Torres ]PER }LOC` (sent 1244)
  - `si { [ Herrera ]PER }LOC , pese a haber dimitido` (sent 646)
  - `{ [ Blanco ]PER }ORG decidió escribir este libro` (sent 1275)
- Very few boundary errors (9) and misses (7)

## 4. Suggested outline for the section, with questions to answer

1. **Setup**
   - Which model, which split and which unit of analysis?
   - Why use entity-level rather than token-level counts?
2. **Overall picture**
   - What share of errors are type, boundary or missed?
   - What does that say about detection vs classification?
3. **Per-type findings** (one short paragraph per type)
   - Which confusion dominates for each type?
   - Is it the model's fault, the data's ambiguity (metonymy), or annotation inconsistency (ITA, ESP, Chile)?
4. **What the new features fixed and what they didn't**
   - Use the two matrices
   - Why might affixes and the wider window help ORG and PER but not LOC?
   - Why did LOC→ORG get slightly worse?
5. **Annotation issues**
   - Are some "errors" really label noise?
   - How would you show this fairly? Count them, and don't overclaim.
6. **Ideas, not done** (tie to limitations)
   - Gazetteers of countries and companies
   - Handling the sports-code pattern `( ITA - team )`
   - Including quote marks in MISC spans
   - Larger context for "X de Y" names

Questions to think through before writing:

- Is LOC vs ORG for countries in sports results a real model error, or would two human annotators also disagree?
- Why is MISC recall only 0.50? What do MISC entities have in common that capitalisation and suffixes don't capture?
- Which examples would you put in the report? Pick 2 or 3, not all.
- Do the same patterns appear in the HMM? (Optional: rerun the analysis on HMM predictions.)
