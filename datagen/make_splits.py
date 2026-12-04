"""Split generated data into train / held-out test by source text, and make the smaller training subsets.

  pilot.jsonl -> pilot_train.jsonl (90% of source texts), pilot_test.jsonl (10%)
  pilot_train.jsonl -> pilot_train_half.jsonl (50% of source texts, used by notebook.ipynb),
                       pilot_train_quarter.jsonl (25%)

A source text and all its corrupted versions always land in the same file. Groups are renamed to
'wiki-<n>'. Seeded, so the output is identical on every run.

Usage: python make_splits.py --dir ../data/generated
"""
import argparse
import json
import random
from pathlib import Path


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="../data/generated")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    d = Path(args.dir)

    rows = [json.loads(line) for line in open(d / "pilot.jsonl", encoding="utf-8")]
    groups = sorted({r["group"] for r in rows})
    random.Random(args.seed).shuffle(groups)
    test_groups = set(groups[: len(groups) // 10])
    train, test = [], []
    for r in rows:
        (test if r["group"] in test_groups else train).append(dict(r, group=f"wiki-{r['group']}"))
    write(d / "pilot_train.jsonl", train)
    write(d / "pilot_test.jsonl", test)

    train_groups = sorted({r["group"] for r in train})
    random.Random(args.seed).shuffle(train_groups)
    for name, frac in (("quarter", 0.25), ("half", 0.5)):
        keep = set(train_groups[: int(len(train_groups) * frac)])
        write(d / f"pilot_train_{name}.jsonl", [r for r in train if r["group"] in keep])

    for name in ("pilot_train", "pilot_test", "pilot_train_half", "pilot_train_quarter"):
        print(f"{name}.jsonl: {sum(1 for _ in open(d / f'{name}.jsonl', encoding='utf-8'))} rows")


if __name__ == "__main__":
    main()
