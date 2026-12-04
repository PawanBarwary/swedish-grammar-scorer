---
language:
- sv
base_model: KB/bert-base-swedish-cased
pipeline_tag: text-classification
datasets:
- pbarw/swedish-grammar-error-chains
---

# Swedish grammaticality scorer (BERT-base)

Scores Swedish text from 0 (ungrammatical) to 1 (correct). Fine-tuned from
[KB/bert-base-swedish-cased](https://huggingface.co/KB/bert-base-swedish-cased) (125M parameters) with
a single output logit; the score is `sigmoid(logit)`.

## Usage

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "pbarw/swedish-grammaticality-bert"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo).eval()

texts = ["Igår gick jag till affären.", "Igår jag gick till affär."]
with torch.no_grad():
    enc = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    scores = torch.sigmoid(model(**enc).logits.squeeze(-1))
print(scores.tolist())
```

## Training

Two stages, both with binary cross-entropy against the soft score plus a pairwise ranking loss over all
pairs in a batch:

1. 3 epochs on 5,930 synthetic texts with rule-based grammatical errors
   ([dataset](https://huggingface.co/datasets/pbarw/swedish-grammar-error-chains), config `half`).
2. Up to 4 epochs on the task's 478 annotated training texts (85% train, 15% validation split by
   group); the epoch with the best validation Spearman is kept.

Batch size 16, AdamW (weight decay 0.01), learning rate 3e-5 then 2e-5, 10% linear warmup, max length
256, seed 0. Code and step-by-step instructions to reproduce from scratch are in the [GitHub repository](https://github.com/PawanBarwary/swedish-grammar-scorer)
(`notebook.ipynb`, `REPRODUCE.md`).

## Results

5-fold cross-validation over all 598 annotated texts, 3 seeds (full 12k synthetic set): Spearman
0.846 ± 0.001, ROC-AUC 0.970. With the 6k set used for this model: Spearman 0.841 ± 0.007.
Fine-tuning on the annotated texts alone gives 0.789 / 0.953.

## Limitations

Synthetic training errors come from encyclopedic Wikipedia text, and their scores follow rules inferred
from a small annotated set. Scores for informal text or error types not covered may be less reliable.
