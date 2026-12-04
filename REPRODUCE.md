# Reproducing from scratch

Every step is seeded (seed 0). Steps 2–3 were checked to reproduce the shipped files byte for byte.
Times are for an Apple M1 Pro with 16 GB RAM.

## 1. Environment

```bash
python3.13 -m venv .venv          # Python 3.13.5
source .venv/bin/activate
pip install -r requirements.txt   # exact versions; requirements-lock.txt pins every package
```

## 2. Clean Swedish sentences (~3 min)

Download the first 250 MB of Språkbanken's annotated Swedish Wikipedia (CC BY 4.0). The archive is a
single bz2 stream, so the beginning of the file can be read on its own.

```bash
mkdir -p data/raw
curl -L -r 0-249999999 https://sprakbanken.se/nedladdningar/wikipedia-sv.xml.bz2 -o data/raw/wikipedia-sv.head.xml.bz2
shasum -a 256 data/raw/wikipedia-sv.head.xml.bz2
# expected: bc331544111cf9e0c71e38ab544e8c9f450952a55e5e051e577785b29ff2b7b0
```

If the checksum differs, Språkbanken has updated the file and the generated data will differ too. The
published dataset on the Hugging Face Hub is the exact version used.

```bash
cd datagen
python corpus.py --input ../data/raw/wikipedia-sv.head.xml.bz2 --output ../data/raw/clean_texts.jsonl
# -> read 796826 sentences, wrote 116643 texts from 56352 articles
```

## 3. Generated training data (~4 min)

```bash
python generate.py --input ../data/raw/clean_texts.jsonl --output ../data/generated/pilot.jsonl --n-texts 5000
# -> wrote 13305 rows from 5000 source texts
python make_splits.py --dir ../data/generated
# -> pilot_train 11977, pilot_test 1328, pilot_train_half 5930, pilot_train_quarter 2949 rows
python audit.py --input ../data/generated/pilot.jsonl --report ../data/generated/AUDIT.md   # integrity checks
python test_rules.py                                                                     # unit tests per rule
cd ..
```

`data/generated/pilot_train_half.jsonl` is the file the notebook trains on.

## 4. Train and evaluate (~17 min)

Run `notebook.ipynb` top to bottom, in Jupyter or headless:

```bash
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

It trains the reference model and the final model, prints test-set results, and saves the final model
in Hugging Face format to `model/` (with `model_card.md` as its README).

**Determinism.** Seeds are set for Python, NumPy and PyTorch, including the initialisation of the
output layer, and the validation split uses a fixed `random_state`. On CPU and CUDA this makes runs
repeatable. On Apple's MPS backend some GPU kernels are non-deterministic, so results can differ slightly
between runs even with the same seeds (in our runs, about ±0.01 on validation Spearman).

## 5. Predict

```bash
python predict.py --input data/test.jsonl --output scores.jsonl
python evaluate.py                 # the task's own check: format, Spearman, ROC-AUC, speed
```

`predict.py` uses `model/` if it exists, otherwise the published model on the Hub.

## 6. Publish to the Hugging Face Hub

The model and dataset are published as `pbarw/swedish-grammaticality-bert` and `pbarw/swedish-grammar-error-chains`. To publish your own copy, replace `pbarw` in `predict.py`, `model_card.md` and `hf_dataset/README.md` with your username, then:

```bash
hf auth login
hf upload pbarw/swedish-grammaticality-bert model .
hf upload pbarw/swedish-grammar-error-chains hf_dataset . --repo-type dataset
```
