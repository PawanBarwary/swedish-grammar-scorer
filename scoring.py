"""Score targets for generated data, following the rules in SCORING_RULES.md."""

GOOD = 0.95
GOOD_INFORMAL = 0.85
EXTRA_ERROR_PENALTY = 0.15
FLOOR = 0.05

# Score of a text with exactly one error of this type.
FIRST_ERROR = {
    "word_order": 0.35,       # V2 violation, misplaced constituents
    "verb_form": 0.35,        # tense, infinitive/imperative/supine mix-ups
    "definiteness": 0.35,     # affär vs affären
    "adverb_placement": 0.40, # negation/adverb in subordinate clause
    "missing_word": 0.40,
    "plural": 0.40,
    "agreement": 0.40,        # adjective agreement
    "gender": 0.40,           # en/ett
    "preposition": 0.45,
    "extra_word": 0.45,
    "pronoun": 0.45,          # sin/hans/deras, de/dem
    "compound_split": 0.45,   # vinter jacka
}


def score(error_types, informal=False, unintelligible=False):
    """Score for a text with the given list of error types (empty list = correct text)."""
    if unintelligible:
        return 0.0
    if not error_types:
        return GOOD_INFORMAL if informal else GOOD
    # The most severe error sets the starting band; every other error costs a fixed penalty.
    first = min(FIRST_ERROR[e] for e in error_types)
    return round(max(FLOOR, first - EXTRA_ERROR_PENALTY * (len(error_types) - 1)), 2)


if __name__ == "__main__":
    assert score([]) == 0.95
    assert score(["preposition"]) == 0.45
    assert score(["word_order"]) == 0.35
    assert score(["gender", "pronoun"]) == 0.25
    assert score(["word_order", "verb_form", "gender"]) == 0.05
    print("ok")
