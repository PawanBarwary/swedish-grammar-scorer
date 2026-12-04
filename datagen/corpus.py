"""Extract clean, annotated Swedish texts from Språkbanken's Sparv-annotated Wikipedia XML.

Output: one JSON line per text (1-3 consecutive sentences from one paragraph), with every token's
word form, part of speech, morphology, lemma, dependency head/relation, compound split and trailing
whitespace. These annotations are what the corruption rules in rules.py operate on.

Usage:
    python corpus.py --input ../data/raw/wikipedia-sv.head.xml.bz2 --output ../data/raw/clean_texts.jsonl
"""
import argparse
import bz2
import json
import random
import re
from collections import Counter
from xml.etree.ElementTree import XMLPullParser

BAD_CHARS = re.compile(r"[|=\[\]{}<>/\\#@*_~^]")
SENTENCE_END = {".", "!", "?"}


def first_alt(value):
    """Sparv set-valued attributes look like '|a|b|'; return the first value or None."""
    parts = [p for p in (value or "").split("|") if p]
    return parts[0] if parts else None


def tail_to_space(tail):
    """Sparv stores trailing whitespace escaped ('\\s', '\\n'); collapse any whitespace to one space."""
    return " " if tail else ""


def parse_token(el, sent_idx):
    return {
        "w": el.text or "",
        "pos": el.get("pos"),
        "msd": el.get("msd") or "",
        "lemma": first_alt(el.get("lemma")),
        "rel": el.get("deprel"),
        "ref": int(el.get("ref")),
        "head": int(el.get("dephead")) if el.get("dephead") else None,
        "comp": first_alt(el.get("compwf")),
        "tail": tail_to_space(el.get("_tail")),
        "sent": sent_idx,
    }


def sentence_ok(tokens):
    words = [t["w"] for t in tokens]
    text = "".join(t["w"] + t["tail"] for t in tokens).strip()
    if not 5 <= len(tokens) <= 40:
        return False
    if "." in words[-2] or (len(words[-2]) <= 2 and words[-2][:1].isupper()):
        return False  # sentence split after an abbreviation ('A.R.', 'St.'): likely a fragment
    if words[-1] not in SENTENCE_END or not words[0][:1].isupper():
        return False
    if BAD_CHARS.search(text) or "(" in text or '"' in text or "”" in text:
        return False
    if sum(t["pos"] == "PM" for t in tokens) > 0.3 * len(tokens):
        return False  # mostly names: little grammar to corrupt
    if sum(any(c.isdigit() for c in w) for w in words) > 2:
        return False  # dates, scores and tables
    if not any(t["pos"] == "VB" and (".PRS" in t["msd"] or ".PRT" in t["msd"]) for t in tokens):
        return False  # needs a finite verb
    return True


def skeleton(tokens):
    """Template signature used to cap near-duplicate stub sentences (e.g. thousands of asteroid stubs)."""
    out = []
    for t in tokens:
        if t["pos"] in ("PM", "RG", "RO") or any(c.isdigit() for c in t["w"]):
            out.append(t["pos"])
        else:
            out.append(t["w"].lower())
    return " ".join(out)


def iter_paragraphs(path):
    """Yield (title, [sentence token lists]) per paragraph. Stops cleanly at a truncated end of file."""
    parser = XMLPullParser(events=("start", "end"))
    title = None
    with bz2.open(path, "rt", encoding="utf-8") as f:
        while True:
            try:
                chunk = f.read(1 << 20)
            except (EOFError, OSError):
                return  # truncated download: we only fetched the first part of the file
            if not chunk:
                return
            parser.feed(chunk)
            for event, el in parser.read_events():
                if event == "start" and el.tag == "text":
                    title = el.get("title")
                elif event == "end" and el.tag == "paragraph":
                    sents = []
                    for s in el.iter("sentence"):
                        if s.find("header") is not None:
                            continue
                        toks = [t for t in s.iter("token")]
                        if any(len(t) for t in toks):  # tokens with nested markup (sub/superscript)
                            sents.append(None)
                            continue
                        sents.append([parse_token(t, 0) for t in toks])
                    yield title, sents
                    el.clear()
                elif event == "end" and el.tag == "text":
                    el.clear()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-per-skeleton", type=int, default=2)
    p.add_argument("--max-per-article", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = random.Random(args.seed)

    skel_count, article_count, n_out, n_sent = Counter(), Counter(), 0, 0
    with open(args.output, "w", encoding="utf-8") as out:
        for title, sents in iter_paragraphs(args.input):
            n_sent += len(sents)
            i = 0
            while i < len(sents):
                # Texts of 1-3 consecutive sentences (toy data is mostly single sentences).
                k = rng.choices([1, 2, 3], weights=[60, 25, 15])[0]
                group = sents[i:i + k]
                i += k
                if len(group) < k or any(s is None or not sentence_ok(s) for s in group):
                    continue
                if article_count[title] >= args.max_per_article:
                    continue
                skels = [skeleton(s) for s in group]
                if any(skel_count[s] >= args.max_per_skeleton for s in skels):
                    continue
                for s in skels:
                    skel_count[s] += 1
                article_count[title] += 1
                tokens = []
                for si, s in enumerate(group):
                    for t in s:
                        t["sent"] = si
                    s[-1]["tail"] = " " if si < len(group) - 1 else ""
                    tokens.extend(s)
                out.write(json.dumps({"title": title, "tokens": tokens}, ensure_ascii=False) + "\n")
                n_out += 1
    print(f"read {n_sent} sentences, wrote {n_out} texts from {len(article_count)} articles")


if __name__ == "__main__":
    main()
