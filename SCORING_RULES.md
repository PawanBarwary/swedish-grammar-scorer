# How scores are assigned in the starter data

Derived from `data/train.jsonl` (478 examples: 239 good, 239 poor). The `error` field lists the
mistakes in each poor text, separated by `;`, which lets us relate scores to error count and type.
`scoring.py` implements these rules for generated data.

## 1. Scores are bimodal

There is a gap between 0.55 and 0.8 that no example falls into.

| Label | Score range | Typical |
|---|---|---|
| good | 0.8 – 1.0 | 0.95 (203 of 239) |
| poor | 0.0 – 0.55 | 0.35 – 0.45 (174 of 239) |

## 2. Good texts

- **0.95** is the default for correct text.
- **1.0** (27 texts) shows no pattern that separates it from 0.95: same lengths and same kinds of sentences
  (*"Hon sover redan."*, *"Vad kostar biljetten?"*). It looks like annotator noise.
- **0.8 – 0.9** (9 texts) are grammatical but **informal or slightly unidiomatic**:
  *"Vi drog hem rätt tidigt, typ vid tio"* (0.8), *"Ärligt talat vet jag inte riktigt vad jag vill plugga"* (0.85),
  *"Mjölken har gått ut."* (0.9).

**Rule:** correct text = 0.95; correct but colloquial/informal = 0.85.

## 3. Poor texts: the number of errors decides the score band

| Errors | n | Mean score | Range |
|---|---|---|---|
| 1 | 184 | 0.39 | mostly 0.35 – 0.45 |
| 2 | 47 | 0.23 | mostly 0.20 – 0.25 |
| 3 | 8 | 0.09 | 0.05 – 0.15 |
| unintelligible ("word salad") | 1 | 0.00 | |

Each extra error costs about **0.15**. Text length does **not** matter (Spearman 0.09 between word count and
score for one-error texts): it is the count of errors, not the error density.

## 4. Within one error, severity moves the score by about ±0.05

Mean score of one-error texts by error type:

| Severity | Error type | n (1-error) | Mean | Example from the data |
|---|---|---|---|---|
| **severe** (≈0.35) | V2 / word order | 22 | 0.33 | *Igår jag gick* (should be *Igår gick jag*) |
| | verb form / tense | 35 | 0.36 | *Den nya chef vara* (should be *är*) |
| | definiteness | 14 | 0.37 | *till affär* (should be *affären*) |
| **medium** (≈0.40) | adverb / negation placement | 12 | 0.39 | *att budgeten var inte* (should be *inte var*) |
| | missing word | 22 | 0.40 | *regnar i morgon* (missing subject *det*) |
| | plural form | 11 | 0.40 | *medarbetarer* (should be *medarbetare*) |
| | adjective agreement | 25 | 0.41 | *en ovanligt varmt höst* (should be *varm*) |
| | gender (en/ett) | 28 | 0.41 | *en gemensam avtal* (should be *ett gemensamt*) |
| **mild** (≈0.45) | preposition | 17 | 0.43 | *vänta för bussen* (should be *på*) |
| | extra word | 3 | 0.43 | *förmågan för att* |
| | pronoun (sin/hans, de/dem) | 14 | 0.45 | *De sålde deras hus* (should be *sitt*) |
| | compound split | 11 | 0.45 | *vinter jacka* (should be *vinterjacka*) |

Rare types seen once or twice: subject case (*Jag och min syster*), superlative form, anglicism, word choice.

Very subtle single errors can reach **0.50 – 0.55** (*"Matchen var jämnt"*, *"första gången hon har sett"*).

## 5. Error-type frequency (all poor texts, a text can have several)

verb form/tense 52 · adjective agreement 43 · gender 37 · V2/word order 37 · definiteness 32 · missing word 32 ·
pronoun 26 · adverb/negation placement 22 · preposition 18 · plural 15 · compound split 15 · extra word 4 · other 5

## 6. Scoring rule for new data

```
no errors:          0.95   (0.85 if correct but informal)
first error:        severe 0.35 | medium 0.40 | mild 0.45
each extra error:   -0.15
floor:              0.05   (0.00 only for unintelligible text)
```

This reproduces the band means above (1 error ≈ 0.40, 2 ≈ 0.25, 3 ≈ 0.10).

**Check:** applying the rule to the error descriptions in `train.jsonl` gives Spearman **0.956** with the real
scores (mean absolute error 0.015). On poor texts only: Spearman 0.871, mean absolute error 0.021.

## Caveats

- The labels look rule-based plus some noise (0.95 vs 1.0, 0.35 vs 0.45 within one type).
  The hidden test set may be labelled the same way, but that is an assumption.
- Spearman and ROC-AUC only care about ordering, so matching the exact values matters less than getting
  the order right: good > 1 mild error > 1 severe error > 2 errors > 3 errors.
- Counts per type are small (11–35), so the severity tiers are approximate.
