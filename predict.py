"""Score Swedish texts for grammatical correctness (0 = poor, 1 = good).

    python predict.py --input test.jsonl --output scores.jsonl

Input lines are {"id": ..., "text": ...}; output lines are {"id": ..., "score": <float in [0, 1]>}.
Uses the local `model/` folder written by notebook.ipynb if it exists, otherwise the published model
on the Hugging Face Hub.
"""
import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HUB_MODEL = "pbarw/swedish-grammaticality-bert"
LOCAL_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")


@torch.no_grad()
def score_texts(texts, tok, model, device, batch_size=32):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths batch faster
    scores = np.empty(len(texts))
    for k in range(0, len(order), batch_size):
        idx = order[k:k + batch_size]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=256,
                  return_tensors="pt").to(device)
        scores[idx] = torch.sigmoid(model(**enc).logits.squeeze(-1).float()).cpu().numpy()
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    parser.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    parser.add_argument("--model", default=None, help="model folder or Hub ID (default: ./model, else the Hub model)")
    args = parser.parse_args()

    model_path = args.model or (LOCAL_MODEL if os.path.isdir(LOCAL_MODEL) else HUB_MODEL)
    device = os.environ.get("DEVICE") or (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, dtype=dtype).to(device).eval()

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8")]
    scores = score_texts([r["text"] for r in rows], tok, model, device)
    with open(args.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": float(s)}) + "\n")
