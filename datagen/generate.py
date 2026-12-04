"""Generate graded error chains from clean annotated texts.

For each clean text we emit the original (0 errors) and then add errors one at a time, so one source
text yields a chain: 0 errors > 1 error > 2 errors > 3 errors. Every version gets a score from
../scoring.py and the character spans of its errors.

Diversity is enforced by a balancing sampler, not left to chance:
  * error type     - each type is drawn towards a target share (deficit-weighted)
  * sub-type       - within a type, rarer sub-types (e.g. 'sub:inverted' word order) are preferred
  * position       - each error's location is binned by relative position in the text (5 bins);
                     under-filled bins for that type are preferred, so errors do not cluster at the start
  * concrete change - repeated changes ('en→ett') are down-weighted so one swap cannot dominate a type
  * within a chain - errors never touch or neighbour each other, and a type is not repeated in one text

Usage:
    python generate.py --input ../data/raw/clean_texts.jsonl --output ../data/generated/pilot.jsonl --n-texts 5000
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scoring import FIRST_ERROR, score  # noqa: E402
from rules import Lexicon, all_candidates, apply_edit, render  # noqa: E402

# Target share of each error type: half the toy-data frequency, half uniform.
TOY_FREQ = {"verb_form": 52, "agreement": 43, "gender": 37, "word_order": 37, "definiteness": 32,
            "missing_word": 32, "pronoun": 26, "adverb_placement": 22, "preposition": 18, "plural": 15,
            "compound_split": 15, "extra_word": 4}
_total = sum(TOY_FREQ.values())
TARGET = {k: 0.5 * v / _total + 0.5 / len(TOY_FREQ) for k, v in TOY_FREQ.items()}
assert set(TARGET) == set(FIRST_ERROR)

N_BINS = 5
CHANGE_CAP = 0.15
OPEN_VOCAB = {"verb_form", "agreement", "definiteness", "plural", "compound_split"}
ARTIFACT = re.compile(r" [.,!?:;]|  ")


def position_bin(edit, n_tokens):
    return min(N_BINS - 1, int(N_BINS * edit.anchor / max(1, n_tokens - 1)))


class Balancer:
    def __init__(self, rng):
        self.rng = rng
        self.type = Counter()
        self.sub = Counter()
        self.bin = Counter()
        self.change = Counter()
        self.total = 0

    def need(self, t):
        """>1 when type t is below its target share, <1 when above."""
        return (TARGET[t] * (self.total + 1) + 1) / (self.type[t] + 1)

    def worth_starting(self, cands, threshold=1.0):
        """Skip a source text if every error type it allows is already over target (we have spare texts)."""
        return max(self.need(c.type) for c in cands) >= threshold

    def choose(self, cands, n_tokens):
        # Lexical cap: in open-vocabulary types, no single change may exceed CHANGE_CAP of the type.
        cands = [c for c in cands if c.type not in OPEN_VOCAB
                 or self.change[(c.type, c.change)] < max(20, CHANGE_CAP * self.type[c.type])] or cands
        # Prefer types still below target whenever the text allows one.
        cands = [c for c in cands if self.need(c.type) >= 1] or cands
        types = sorted({c.type for c in cands})
        # Error type: target share times (expected / actual)^2, so types above target fall off sharply.
        tw = [TARGET[t] * self.need(t) ** 2 for t in types]
        etype = self.rng.choices(types, weights=tw)[0]
        pool = [c for c in cands if c.type == etype]
        weights = []
        for c in pool:
            b = position_bin(c, n_tokens)
            w = 1.0 / (1 + self.sub[(etype, c.subtype)])
            w *= 1.0 / (1 + self.bin[(etype, b)]) ** 1.5
            w *= 1.0 / (1 + self.change[(etype, c.change)] / 3)
            weights.append(w)
        return self.rng.choices(pool, weights=weights)[0]

    def record(self, edit, n_tokens):
        self.total += 1
        self.type[edit.type] += 1
        self.sub[(edit.type, edit.subtype)] += 1
        self.bin[(edit.type, position_bin(edit, n_tokens))] += 1
        self.change[(edit.type, edit.change)] += 1


def error_spans(tokens, marked):
    """Character spans of marked tokens in the rendered text (adjacent marked tokens are merged)."""
    spans, pos = [], 0
    for t in tokens:
        start, end = pos, pos + len(t["w"])
        if t["id"] in marked:
            if spans and spans[-1][1] + 1 >= start:
                spans[-1][1] = end
            else:
                spans.append([start, end])
        pos = end + len(t["tail"])
    return spans


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--n-texts", type=int, default=5000)
    p.add_argument("--depth-weights", type=float, nargs=3, default=[50, 30, 20],
                   help="share of chains that stop at 1, 2 or 3 errors")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = random.Random(args.seed)

    texts = [json.loads(line) for line in open(args.input, encoding="utf-8")]
    lex = Lexicon()
    for r in texts:
        for t in r["tokens"]:
            lex.add(t)
    rng.shuffle(texts)

    bal = Balancer(rng)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    n_written, n_used, depth_hist = 0, 0, Counter()
    with open(args.output, "w", encoding="utf-8") as out:
        for group, r in enumerate(texts):
            if n_used >= args.n_texts:
                break
            tokens = [dict(t, id=k) for k, t in enumerate(r["tokens"])]
            if ARTIFACT.search(render(tokens)):
                continue  # source text already has spacing artifacts ('Irland , död')
            next_id = len(tokens)
            depth = rng.choices([1, 2, 3], weights=args.depth_weights)[0]
            versions = [(tokens, [], set())]  # (tokens, errors so far, marked ids)
            for _ in range(depth):
                cur, errors, marked = versions[-1]
                blocked = set()
                for k, t in enumerate(cur):
                    if t["id"] in marked:
                        blocked.update((k - 1, k, k + 1))
                used_types = {e["type"] for e in errors}
                cands = [c for c in all_candidates(cur, lex, rng)
                         if not blocked.intersection(c.touched) and c.type not in used_types]
                if not cands or (not errors and not bal.worth_starting(cands)):
                    break
                edit = bal.choose(cands, len(cur))
                new, new_marked, next_id = apply_edit(cur, edit, next_id)
                if render(new) == render(cur):
                    break
                bal.record(edit, len(cur))
                err = {"type": edit.type, "subtype": edit.subtype, "change": edit.change,
                       "position": round(edit.anchor / max(1, len(cur) - 1), 3)}
                versions.append((new, errors + [err], marked | new_marked))
            if len(versions) == 1:
                continue  # no rule applied: skip the text entirely so good/poor stay paired
            n_used += 1
            depth_hist[len(versions) - 1] += 1
            for level, (toks, errors, marked) in enumerate(versions):
                types = [e["type"] for e in errors]
                row = {
                    "id": f"wiki-{group}-{level}",
                    "text": render(toks),
                    "score": score(types),
                    "label": "poor" if errors else "good",
                    "n_errors": level,
                    "errors": errors,
                    "error_spans": error_spans(toks, marked),
                    "group": group,
                    "source": r["title"],
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_written += 1
    print(f"wrote {n_written} rows from {n_used} source texts; chain depths {dict(sorted(depth_hist.items()))}")


if __name__ == "__main__":
    main()
