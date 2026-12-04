# Swedish grammaticality scorer

Scores Swedish text from 0 (ungrammatical) to 1 (correct) with a fine-tuned Swedish BERT-base
(125M parameters). It is trained first on generated texts with rule-based grammatical errors, then on
the task's annotated texts, with a loss that combines cross-entropy and pairwise ranking.

```bash
pip install -r requirements.txt
python predict.py --input data/test.jsonl --output scores.jsonl
```

- Model: [pbarw/swedish-grammaticality-bert](https://huggingface.co/pbarw/swedish-grammaticality-bert)
- Generated training data: [pbarw/swedish-grammar-error-chains](https://huggingface.co/datasets/pbarw/swedish-grammar-error-chains)

## Results

5-fold cross-validation over all 598 annotated texts, 3 seeds (the 120-text test set alone moves by
about ±0.03 between runs):

| Setup | Spearman | ROC-AUC |
|---|---|---|
| Fine-tuning on the task data only | 0.789 | 0.953 |
| + generated data, then task data | 0.828 ± 0.006 | 0.966 |
| + ranking loss over the batch (12k generated texts) | **0.846 ± 0.001** | **0.970** |
| same with the 6k generated texts used in the notebook | 0.841 ± 0.007 | 0.971 |

The provided baseline (ModernBERT-large embeddings + SVR) scores 0.528 / 0.783 on the test set.

## Files

| Path | What it is |
|---|---|
| `notebook.ipynb` | The whole approach, start to finish: data, scoring rules, generated data, model, training, results (~17 min) |
| `predict.py` | Required interface: `python predict.py --input in.jsonl --output out.jsonl` |
| `evaluate.py` | The task's evaluation script (unchanged) |
| `REPRODUCE.md` | Step-by-step reproduction from scratch, including the corpus download and publishing |
| `datagen/` | Error generator: corpus extraction, 12 error rules, chain generation, splits, audit, tests |
| `scoring.py`, `SCORING_RULES.md` | Scoring rules inferred from the task data and used for the generated data |
| `data/` | Task data and the 6k generated training texts used by the notebook |
| `hf_dataset/` | The generated dataset with its card, ready to upload to the Hugging Face Hub |
| `model_card.md` | Card for the published model (copied into `model/` by the notebook) |
| `requirements.txt`, `requirements-lock.txt` | Pinned dependencies (Python 3.13.5) |

## Use of AI assistance

The error generator in `datagen/` was written by Claude (Anthropic's AI assistant) at my direction. The
notebook and the experiment code were also developed with Claude's help. All ideas used in the generator
are listed in section 3 of the notebook and in `datagen/README.md`.

## Data and licenses

The generated data derives from Swedish Wikipedia via Språkbanken Text
(<https://spraakbanken.gu.se/en/resources/wikipedia-sv>), CC BY 4.0. The base model is
[KB/bert-base-swedish-cased](https://huggingface.co/KB/bert-base-swedish-cased).
