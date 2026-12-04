"""Audit a generated dataset: hard integrity checks plus a diversity report (Markdown).

Integrity (the script exits with an error if any check fails):
  * every corrupted version differs from the previous version in its chain
  * no formatting artifacts: double spaces, space before punctuation, lowercase first letter
  * error spans are non-empty and inside the text; scores match scoring.py; labels match error counts

Diversity report:
  * error-type shares vs targets, sub-type counts
  * position spread: errors per relative-position bin (start ... end) for each type, with normalized entropy
    (1.0 = perfectly even over the 5 bins)
  * lexical spread: number of distinct concrete changes per type and the share of the most common one
  * random examples per sub-type with the error highlighted, for manual review

Usage: python audit.py --input ../data/generated/pilot.jsonl --report ../data/generated/AUDIT.md
"""
import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scoring import score  # noqa: E402
from generate import N_BINS, TARGET  # noqa: E402


def entropy(counts, k):
    n = sum(counts)
    if n == 0:
        return 0.0
    return -sum(c / n * math.log(c / n) for c in counts if c) / math.log(k)


def highlight(text, spans):
    out, last = [], 0
    for s, e in spans:
        out.append(text[last:s] + "**" + text[s:e] + "**")
        last = e
    return "".join(out) + text[last:]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--examples", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = random.Random(args.seed)

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8")]
    chains = defaultdict(list)
    for r in rows:
        chains[r["group"]].append(r)

    # ------------------------------------------------------------------ integrity
    problems = []
    for g, chain in chains.items():
        chain.sort(key=lambda r: r["n_errors"])
        if chain[0]["n_errors"] != 0:
            problems.append(f"group {g}: no clean version")
        for prev, cur in zip(chain, chain[1:]):
            if prev["text"] == cur["text"]:
                problems.append(f"{cur['id']}: identical to previous version")
    for r in rows:
        t = r["text"]
        if "  " in t or re.search(r" [.,!?:;]", t) or t[:1].islower() or t[:1] in ".,!?:;":
            problems.append(f"{r['id']}: formatting artifact: {t!r}")
        if r["n_errors"] != len(r["errors"]) or (r["label"] == "poor") != (r["n_errors"] > 0):
            problems.append(f"{r['id']}: label/error count mismatch")
        if abs(r["score"] - score([e["type"] for e in r["errors"]])) > 1e-9:
            problems.append(f"{r['id']}: score does not match scoring.py")
        if r["n_errors"] and not r["error_spans"]:
            problems.append(f"{r['id']}: poor text without error spans")
        for s, e in r["error_spans"]:
            if not 0 <= s < e <= len(t):
                problems.append(f"{r['id']}: span {s}-{e} outside text")
    if problems:
        print(f"{len(problems)} integrity problems, first 20:")
        print("\n".join(problems[:20]))
        sys.exit(1)

    # ------------------------------------------------------------------ statistics
    errors = []  # (row, error) for the error *added* at each level
    for chain in chains.values():
        for r in chain[1:]:
            errors.append((r, r["errors"][-1]))
    by_type = defaultdict(list)
    for r, e in errors:
        by_type[e["type"]].append((r, e))

    L = []
    L.append(f"# Generated data audit: `{Path(args.input).name}`\n")
    L.append("All integrity checks passed: every corrupted version differs from its parent, no formatting "
             "artifacts, spans valid, scores match `scoring.py`.\n")
    n_err = Counter(r["n_errors"] for r in rows)
    L.append(f"**{len(rows)} rows** from **{len(chains)} source texts** "
             f"({len({r['source'] for r in rows})} distinct articles).\n")
    L.append("| Errors | Rows | Score |\n|---|---|---|")
    for k in sorted(n_err):
        sc = Counter(r["score"] for r in rows if r["n_errors"] == k)
        L.append(f"| {k} | {n_err[k]} | " + ", ".join(f"{s:g}×{c}" for s, c in sorted(sc.items())) + " |")
    lengths = [len(r["text"].split()) for r in rows if r["n_errors"] == 0]
    L.append(f"\nClean text length: median {sorted(lengths)[len(lengths) // 2]} words, "
             f"range {min(lengths)}–{max(lengths)}.\n")

    L.append("## Error types\n")
    L.append("Position bins split each text into 5 equal parts (start → end); *even* is the normalized entropy "
             "of that spread (1.00 = perfectly even). *Top change* is the share of the single most common "
             "concrete change within the type.\n")
    L.append("| Type | n | Share | Target | Position bins | Even | Distinct changes | Top change |")
    L.append("|---|---|---|---|---|---|---|---|")
    total = len(errors)
    worst = []
    for t in sorted(TARGET, key=lambda t: -len(by_type[t])):
        items = by_type[t]
        bins = Counter(min(N_BINS - 1, int(N_BINS * e["position"])) for _, e in items)
        bc = [bins[b] for b in range(N_BINS)]
        ch = Counter(e["change"] for _, e in items)
        top, top_n = ch.most_common(1)[0] if ch else ("-", 0)
        ev = entropy(bc, N_BINS)
        worst.append((ev, t))
        L.append(f"| {t} | {len(items)} | {len(items) / max(1, total):.1%} | {TARGET[t]:.1%} | "
                 f"{' / '.join(map(str, bc))} | {ev:.2f} | {len(ch)} | {top} ({top_n / max(1, len(items)):.0%}) |")

    L.append("\n## Sub-types\n")
    for t in sorted(TARGET):
        sub = Counter(e["subtype"] for _, e in by_type[t])
        L.append(f"- **{t}**: " + ", ".join(f"{s} ({c})" for s, c in sub.most_common()))

    L.append("\n## Examples per sub-type (random, error in bold)\n")
    L.append("Review these by hand: every corrupted sentence should be clearly ungrammatical.\n")
    for t in sorted(TARGET):
        L.append(f"### {t}\n")
        by_sub = defaultdict(list)
        for r, e in by_type[t]:
            by_sub[e["subtype"]].append((r, e))
        for s in sorted(by_sub):
            for r, e in rng.sample(by_sub[s], min(args.examples, len(by_sub[s]))):
                # Highlight only the span added at this level (the last error).
                prev = next(x for x in chains[r["group"]] if x["n_errors"] == r["n_errors"] - 1)
                L.append(f"- `{s}` {e['change']}  \n  {highlight(r['text'], r['error_spans'])}  \n"
                         f"  <sub>was: {prev['text']}</sub>")
        L.append("")

    Path(args.report).write_text("\n".join(L), encoding="utf-8")
    print(f"integrity OK; {len(rows)} rows, {total} errors; least even position spread: "
          + ", ".join(f"{t} {e:.2f}" for e, t in sorted(worst)[:3]))
    print(f"report written to {args.report}")


if __name__ == "__main__":
    main()
