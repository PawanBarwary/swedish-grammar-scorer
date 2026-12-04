# Synthetic grammatical-error data from Swedish Wikipedia

Builds graded training data: clean Swedish text plus versions with 1, 2 and 3 grammatical errors,
scored with the rules in [`../SCORING_RULES.md`](../SCORING_RULES.md) (`../scoring.py`).

Source: [Språkbanken's Swedish Wikipedia corpus](https://spraakbanken.gu.se/en/resources/wikipedia-sv)
(CC BY 4.0, Sparv-annotated with part of speech, morphology, lemmas, dependency parses and compound
analysis). A dataset published from this must credit Språkbanken and Wikipedia under CC BY 4.0.

## Pipeline

```bash
# 1. First 250 MB of the corpus (~800k sentences); the file is one bz2 stream, so it is read from the start
curl -L -r 0-249999999 https://sprakbanken.se/nedladdningar/wikipedia-sv.xml.bz2 -o ../data/raw/wikipedia-sv.head.xml.bz2

# 2. Clean texts (1-3 sentences) with token annotations
python corpus.py --input ../data/raw/wikipedia-sv.head.xml.bz2 --output ../data/raw/clean_texts.jsonl

# 3. Error chains
python generate.py --input ../data/raw/clean_texts.jsonl --output ../data/generated/pilot.jsonl --n-texts 5000

# 4. Integrity checks + diversity report (exits non-zero on any integrity problem)
python audit.py --input ../data/generated/pilot.jsonl --report ../data/generated/AUDIT.md

# Unit tests for the rules
python test_rules.py
```

All steps are seeded (`--seed`, default 0).

## Files

| File | Role |
|---|---|
| `corpus.py` | Streams the XML, keeps clean sentences (5–40 tokens, finite verb, no markup/tables/abbreviation fragments, ≤30% names), caps near-duplicate stub templates and texts per article |
| `rules.py` | 12 error rules on the annotations, each returning *every* possible site; a corpus-built lexicon supplies real word forms (*röd → rött*, *gå → gick*) |
| `generate.py` | Chains + the balancing sampler |
| `audit.py` | Integrity checks and the diversity report |
| `test_rules.py` | Hand-annotated sentences with the exact expected output of every rule, and cases where a rule must *not* fire |

## Error types (keys of `scoring.py`)

| Type | Sub-types | Example |
|---|---|---|
| `gender` | article, article+adj, possessive, possessive+adj | *en → ett förökningsstrategi* |
| `agreement` | attributive/predicative × UTR/NEU/A form | *en kinesiskt simmare*, *materialet är stabil* |
| `definiteness` | def→indef, indef→def | *i stadsdel Järnbrott*, *en sången* |
| `word_order` | main clause after adverbial / after clause, inverted subordinate clause | *Även i Paris han grundade*, *som färdades den danska armén* |
| `adverb_placement` | main clause (adverb before finite verb), subordinate clause (clause adverb after verb) | *Låten aldrig spelades*, *som stämde inte överens* |
| `verb_form` | prs→inf, prt→inf, inf→prs, sup→prt, sup→inf | *Röda havet som tillhöra*, *lärde sig att läser*, *har skriva* |
| `pronoun` | subject→object, object→subject, reflexive in subject, reflexive possessive | *Honom började*, *Sin första diktsamling* |
| `preposition` | 11 common confusions | *väster för*, *uppkallad på* |
| `compound_split` | noun, adjective | *huvud staden*, *ljus bruna* |
| `missing_word` | article, formal subject *det*, subject pronoun, auxiliary *har* | *Finns även…*, *Författaren under många år* |
| `extra_word` | *att* after modal, double comparative | *skulle att vara*, *mer äldre* |
| `plural` | regular-paradigm overgeneralization (*-ar/-or/-er*) | *personor*, *soldatar*, *exemplarer* |

## How diversity is enforced

The sampler in `generate.py` balances five things at once:

1. **Error type**: weighted by (target share / actual share)²; targets are half toy-data frequency, half uniform.
2. **Text selection**: a source text is skipped if every error it allows is already over target. There are ~80k clean
   texts for 5k chains, so rare types (word order, adverb placement) fill up from the texts that allow them.
3. **Sub-type**: rarer sub-types are preferred within a type.
4. **Position**: each error's relative position in the text is binned in 5; under-filled bins for that type are
   preferred (weight ∝ 1/(1+count)^1.5).
5. **Concrete change**: repeated changes are down-weighted, and in open-vocabulary types (verb form, agreement,
   definiteness, plural, compound split) no single change may exceed 15% of the type.

Within a chain, errors never touch or neighbour each other and a type is never repeated.

## Known limitations

- **Register**: only encyclopedic Wikipedia prose. The toy and hidden test sets also have everyday and informal text.
- **Inherent position skew**: subject pronouns and finite verbs come early in Swedish sentences, so `pronoun`,
  `verb_form` and `word_order` errors lean towards the start (evenness 0.89–0.93 vs ~1.0 for the others).
- **Parser errors**: rules trust Sparv's tags and parses; a wrong parse can produce a wrong or still-grammatical
  "error". The rules are written conservatively, but spot-check `AUDIT.md`.
- **Edge cases**: a few lexicalized words still get split (*församling → för samling*), and preposition swaps
  can occasionally land on an acceptable alternative.
