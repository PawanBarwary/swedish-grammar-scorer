---
license: cc-by-4.0
language:
- sv
task_categories:
- text-classification
pretty_name: Swedish grammatical error chains from Wikipedia
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: train
    path: pilot_train.jsonl
  - split: test
    path: pilot_test.jsonl
- config_name: half
  data_files:
  - split: train
    path: pilot_train_half.jsonl
---

# Swedish grammatical error chains from Wikipedia

Synthetic training data for scoring Swedish grammaticality on a 0–1 scale. Correct sentences from
Swedish Wikipedia are corrupted with rule-based grammatical errors, adding one error at a time, so every
source text yields a chain of versions with 0, 1, 2 or 3 errors. Each version is scored with rules
derived from a small human-annotated set: 0.95 for correct text; for one error 0.35–0.45 depending
on the type; each further error costs 0.15 (floor 0.05).

| File | Rows | Source texts | Use |
|---|---|---|---|
| `pilot_train.jsonl` | 11,977 | 4,500 | full training set |
| `pilot_train_half.jsonl` | 5,930 | 2,250 | half of the training set (used to train the published model) |
| `pilot_test.jsonl` | 1,328 | 500 | held-out source texts |

A source text and all its versions are always in the same file.

## Fields

| Field | Description |
|---|---|
| `text` | the text |
| `score` | grammaticality score in [0, 1] |
| `label` | `good` (no errors) or `poor` |
| `n_errors` | number of inserted errors (0–3) |
| `errors` | list of inserted errors: `type`, `subtype`, the concrete `change` (e.g. `ett→en`) and relative `position` in the text |
| `error_spans` | character spans `[start, end]` of the errors in `text` |
| `group` | id shared by a source text and all its corrupted versions |
| `source` | title of the Wikipedia article |

## Error types

`gender`, `agreement`, `definiteness`, `word_order` (V2), `adverb_placement`, `verb_form`, `pronoun`,
`preposition`, `compound_split`, `missing_word`, `extra_word`, `plural`.

## How it was made

Source sentences come from Språkbanken Text's Swedish Wikipedia corpus, which is annotated by Sparv with
part of speech, morphology, lemmas, dependency parses and compound analysis. Twelve rules use these
annotations to insert errors at known places. A corpus-built lexicon supplies real inflected forms, and
a balancing sampler spreads errors over types, sub-types, sentence positions and concrete word swaps.
All steps are seeded; the generator code and instructions for reproducing this exact dataset are in
the [project's GitHub repository](https://github.com/PawanBarwary/swedish-grammar-scorer) (`datagen/`, `REPRODUCE.md`).

The generator was written by Claude (Anthropic's AI assistant) at the dataset author's direction.

## Limitations

- Encyclopedic register only; no informal or conversational Swedish.
- Rules trust the automatic annotation, so a wrong parse can occasionally give a wrong or
  still-grammatical "error", and a preposition swap can land on an acceptable alternative.
- The scores follow rules inferred from about 10–35 human-scored examples per error type and are an
  approximation of human judgement.

## License and attribution

CC BY 4.0. Derived from Swedish Wikipedia via Språkbanken Text
(<https://spraakbanken.gu.se/en/resources/wikipedia-sv>), both CC BY 4.0.
