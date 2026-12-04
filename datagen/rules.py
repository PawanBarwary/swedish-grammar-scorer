"""Grammatical error rules for Sparv-annotated Swedish text.

Each rule scans a text and returns *every* place it could insert its error, as Edit objects.
The sampler in generate.py then picks which error type and which place to use, so that error
types, sub-types, positions in the text and the concrete word changes stay balanced.

Error types match the keys in ../scoring.py. Word forms come from a corpus-built lexicon
(Lexicon), so corrupted words are real Swedish forms used in the wrong place, not misspellings.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field

PUNCT = {".", ",", "!", "?", ":", ";"}
VOWELS = set("aeiouyåäö")


# --------------------------------------------------------------------------- helpers

def feats(t):
    return set(t["msd"].split("."))


def match_case(src, new):
    return new[:1].upper() + new[1:] if src[:1].isupper() else new


def is_finite(t):
    return t["pos"] == "VB" and ("PRS" in feats(t) or "PRT" in feats(t))


def find_head(tokens, i):
    t = tokens[i]
    if t["head"] is None:
        return None
    for j, u in enumerate(tokens):
        if u["sent"] == t["sent"] and u["ref"] == t["head"]:
            return j
    return None


def children(tokens, i):
    t = tokens[i]
    return [j for j, u in enumerate(tokens) if u["sent"] == t["sent"] and u["head"] == t["ref"]]


def subtree(tokens, i):
    out, stack = {i}, [i]
    while stack:
        for c in children(tokens, stack.pop()):
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def contiguous_span(tokens, i):
    """(start, end) of i's subtree if it is contiguous, else None."""
    sub = subtree(tokens, i)
    lo, hi = min(sub), max(sub)
    return (lo, hi) if len(sub) == hi - lo + 1 else None


def sentence_start(tokens, i):
    return i == 0 or tokens[i - 1]["sent"] != tokens[i]["sent"]


# --------------------------------------------------------------------------- lexicon

def form_class(t):
    """Coarse inflection slot of a token, used to look up other forms of the same lemma."""
    f = feats(t)
    if t["pos"] == "NN" and "NOM" in f:
        num = "SIN" if "SIN" in f else "PLU" if "PLU" in f else None
        dfn = "DEF" if "DEF" in f else "IND" if "IND" in f else None
        return ("NN", num, dfn) if num and dfn else None
    if t["pos"] == "JJ" and "POS" in f:
        if "UTR" in f and "SIN" in f and "IND" in f and "NEU" not in f:
            return ("JJ", "UTR")
        if "NEU" in f and "SIN" in f and "IND" in f and "UTR" not in f:
            return ("JJ", "NEU")
        if "PLU" in f or "DEF" in f:
            return ("JJ", "A")
        return None
    if t["pos"] == "VB" and "AKT" in f:
        for slot in ("PRS", "PRT", "INF", "SUP"):
            if slot in f:
                return ("VB", slot)
    return None


class Lexicon:
    """lemma + inflection slot -> most frequent word form, collected from the corpus."""

    def __init__(self):
        self.counts = defaultdict(Counter)
        self.gender = defaultdict(Counter)
        self.words = Counter()
        self.word_pos = defaultdict(Counter)

    def add(self, t):
        self.words[t["w"].lower()] += 1
        self.word_pos[t["w"].lower()][t["pos"]] += 1
        c = form_class(t)
        if c and t["lemma"] and t["w"].isalpha():
            self.counts[(t["lemma"], c)][t["w"].lower()] += 1
        if t["pos"] == "NN" and t["lemma"]:
            f = feats(t)
            if "UTR" in f or "NEU" in f:
                self.gender[t["lemma"]]["UTR" if "UTR" in f else "NEU"] += 1

    def form(self, lemma, cls, min_count=2):
        c = self.counts.get((lemma, cls))
        if not c:
            return None
        w, n = c.most_common(1)[0]
        return w if n >= min_count else None

    def all_forms(self, lemma, pos):
        return {w for (l, c), cnt in self.counts.items() if l == lemma and c[0] == pos for w in cnt}


# --------------------------------------------------------------------------- edits

@dataclass
class Edit:
    type: str
    subtype: str
    anchor: int        # token index used for position statistics
    touched: list      # token indices this edit reads or changes (overlap control)
    change: str        # concrete change, e.g. "en→ett" (lexical diversity control)
    ops: list = field(default_factory=list)  # ("replace", i, w) | ("delete", i) | ("insert", i, w) | ("move", s, e, to)


def apply_edit(tokens, edit, next_id):
    """Return (new_tokens, ids of tokens to mark as erroneous, next free id). Input is not modified."""
    toks = [dict(t) for t in tokens]
    marked = set()
    (op, *a), = edit.ops  # every rule emits exactly one op
    if op == "replace":
        i, w = a
        toks[i]["w"] = w
        marked.add(toks[i]["id"])
    elif op == "insert":
        i, w = a
        new = {"w": w, "pos": "X", "msd": "", "lemma": None, "rel": None, "ref": -1, "head": None,
               "comp": None, "tail": " ", "sent": toks[i]["sent"], "id": next_id}  # inserted before a word
        if sentence_start(toks, i):
            new["w"] = match_case(toks[i]["w"], w)
            toks[i]["w"] = toks[i]["w"] if toks[i]["pos"] == "PM" else toks[i]["w"][:1].lower() + toks[i]["w"][1:]
        toks.insert(i, new)
        marked.add(next_id)
        next_id += 1
    elif op == "delete":
        i, = a
        was_start = sentence_start(toks, i)
        for j in (i - 1, i + 1):  # a missing word is marked on its neighbours
            if 0 <= j < len(toks) and toks[j]["sent"] == toks[i]["sent"] and toks[j]["w"] not in PUNCT:
                marked.add(toks[j]["id"])
        if i > 0:
            toks[i - 1]["tail"] = toks[i]["tail"]  # 'ord .' must not appear when deleting before punctuation
        del toks[i]
        if was_start and i < len(toks):
            toks[i]["w"] = match_case("X", toks[i]["w"])
    elif op == "move":  # move tokens s..e so that they start at index `to` (in the list without the span)
        s, e, to = a
        first_was_start = sentence_start(toks, s)
        span = toks[s:e + 1]
        rest = toks[:s] + toks[e + 1:]
        if s > 0:
            rest[s - 1]["tail"] = span[-1]["tail"]  # close the gap the span leaves behind
        if to > 0:
            span[-1]["tail"] = rest[to - 1]["tail"]  # span takes over the spacing at its new position
            rest[to - 1]["tail"] = " "
        else:
            span[-1]["tail"] = " "
        if first_was_start and span[0]["pos"] != "PM":
            span[0]["w"] = span[0]["w"][:1].lower() + span[0]["w"][1:]
        toks = rest[:to] + span + rest[to:]
        if first_was_start:
            toks[s if to > s else to]["w"] = match_case("X", toks[s if to > s else to]["w"])
        marked.update(t["id"] for t in span)
    # Spacing is only changed at the edit itself, never elsewhere, so the corrupted text carries
    # no formatting clue that the clean version lacks.
    return toks, marked, next_id


def render(tokens):
    return "".join(t["w"] + t["tail"] for t in tokens)


# --------------------------------------------------------------------------- rules

GENDER_SWAP = {"en": "ett", "ett": "en", "den": "det", "det": "den", "någon": "något", "något": "någon",
               "ingen": "inget", "inget": "ingen", "denna": "detta", "detta": "denna", "min": "mitt",
               "mitt": "min", "din": "ditt", "ditt": "din", "sin": "sitt", "sitt": "sin", "vår": "vårt",
               "vårt": "vår"}


def rule_gender(tokens, lex, rng):
    """Determiner/possessive with the wrong gender: 'ett bok', 'den huset', 'mitt bil'."""
    out = []
    for i, t in enumerate(tokens):
        w = t["w"].lower()
        if t["pos"] not in ("DT", "PS") or t["rel"] != "DT" or w not in GENDER_SWAP or "SIN" not in feats(t):
            continue
        h = find_head(tokens, i)
        if h is None or h <= i or tokens[h]["pos"] != "NN" or "SIN" not in feats(tokens[h]):
            continue
        if not all(tokens[k]["pos"] == "JJ" for k in range(i + 1, h)) or h - i > 3:
            continue
        new = match_case(t["w"], GENDER_SWAP[w])
        sub = ("article" if t["pos"] == "DT" else "possessive") + ("+adj" if h - i > 1 else "")
        out.append(Edit("gender", sub, i, [i, h], f"{w}→{new.lower()}", [("replace", i, new)]))
    return out


def rule_agreement(tokens, lex, rng):
    """Adjective in the wrong form for its noun/subject: 'ett stor hus', 'huset är stor', 'de nya bilen'."""
    out = []
    for i, t in enumerate(tokens):
        if t["pos"] != "JJ" or t["rel"] not in ("AT", "SP") or not t["lemma"]:
            continue
        if t["w"][:1].isupper() and not sentence_start(tokens, i):
            continue  # part of a name: 'Rädda Barnen'
        cls = form_class(t)
        if cls is None:
            continue
        wrong = {("JJ", "UTR"): [("JJ", "NEU"), ("JJ", "A")], ("JJ", "NEU"): [("JJ", "UTR"), ("JJ", "A")],
                 ("JJ", "A"): [("JJ", "UTR"), ("JJ", "NEU")]}[cls]
        options = [f for f in (lex.form(t["lemma"], c) for c in wrong) if f and f != t["w"].lower()]
        if not options:
            continue
        new = match_case(t["w"], rng.choice(options))
        kind = "attributive" if t["rel"] == "AT" else "predicative"
        out.append(Edit("agreement", f"{kind}:{cls[1]}", i, [i], f"{t['w'].lower()}→{new.lower()}",
                        [("replace", i, new)]))
    return out


def rule_definiteness(tokens, lex, rng):
    """Definite where indefinite is needed or vice versa: 'till affär', 'en boken'."""
    out = []
    for i, t in enumerate(tokens):
        cls = form_class(t)
        if not cls or cls[0] != "NN" or cls[1] != "SIN" or not t["lemma"] or not t["w"].isalpha():
            continue
        if cls[2] == "DEF":
            new = lex.form(t["lemma"], ("NN", "SIN", "IND"))
            sub = "def→indef"
        else:
            prev = tokens[i - 1] if i > 0 else None
            if not prev or prev["w"].lower() not in ("en", "ett") or prev["pos"] != "DT":
                continue  # 'en boken' is unambiguous; a bare definite elsewhere can be fine
            new = lex.form(t["lemma"], ("NN", "SIN", "DEF"))
            sub = "indef→def"
        if new and new != t["w"].lower():
            new = match_case(t["w"], new)
            out.append(Edit("definiteness", sub, i, [i], f"{t['w'].lower()}→{new.lower()}", [("replace", i, new)]))
    return out


def rule_word_order(tokens, lex, rng):
    """Verb-second violations.

    main:   fronted constituent + verb + subject  ->  'Igår jag gick'
    sub:    subordinate clause inverted          ->  'eftersom var han sjuk'
    """
    out = []
    for v, t in enumerate(tokens):
        if not is_finite(t):
            continue
        subj = [c for c in children(tokens, v) if tokens[c]["rel"] == "SS"]
        if len(subj) != 1:
            continue
        s = subj[0]
        span = contiguous_span(tokens, s)
        if span is None or span[1] - span[0] > 4:
            continue
        intro = [c for c in children(tokens, v) if tokens[c]["pos"] in ("SN", "HP") and c < v]
        if t["rel"] == "ROOT" and span[0] == v + 1 and not sentence_start(tokens, v):
            if tokens[-1]["w"] == "?" or all(tokens[k]["pos"] in ("KN", "MID", "MAD", "PAD")
                                             for k in range(v) if tokens[k]["sent"] == t["sent"]):
                continue
            fronted_clause = any(tokens[k]["pos"] == "VB" for k in range(v) if tokens[k]["sent"] == t["sent"])
            sub = "main:" + ("after-clause" if fronted_clause else "after-adverbial")
            out.append(Edit("word_order", sub, v, list(range(v, span[1] + 1)), f"V2:{sub}",
                            [("move", span[0], span[1], v)]))
        elif intro and span[1] == v - 1 and span[0] >= 1 and tokens[span[0] - 1]["pos"] in ("SN", "HP") \
                and tokens[span[0]]["pos"] != "HP" and v + 1 < len(tokens):
            # 'eftersom hans bror kom' -> 'eftersom kom hans bror'
            out.append(Edit("word_order", "sub:inverted", v, list(range(span[0], v + 1)), "V2:sub-inverted",
                            [("move", v, v, span[0])]))
    return out


SENTENCE_ADVERBS = {"inte", "aldrig", "alltid", "ofta", "redan", "också", "bara", "ej", "sällan", "nog", "även",
                    "dock", "fortfarande", "endast", "troligen", "förmodligen", "egentligen", "faktiskt",
                    "verkligen", "heller", "numera", "senare", "tidigare", "främst"}


def rule_adverb_placement(tokens, lex, rng):
    """Negation/sentence adverb on the wrong side of the finite verb.

    main clause: 'Jag kan inte' -> 'Jag inte kan'
    subordinate: 'att du inte kan' -> 'att du kan inte'
    """
    out = []
    for n, t in enumerate(tokens):
        w = t["w"].lower()
        if t["pos"] != "AB" or w not in SENTENCE_ADVERBS:
            continue
        # main clause, subject-first: S V ADV -> S ADV V
        v = n - 1
        if v >= 1 and is_finite(tokens[v]) and tokens[v]["rel"] in ("ROOT", "CJ") and tokens[v]["sent"] == t["sent"]:
            kids = children(tokens, v)
            subj = [c for c in kids if tokens[c]["rel"] == "SS"]
            intro = [c for c in kids if tokens[c]["pos"] in ("SN", "HP")]
            # subject directly before the verb (subject-first main clause): 'Han spelade även' -> 'Han även spelade'
            if subj and not intro and contiguous_span(tokens, subj[0]) and contiguous_span(tokens, subj[0])[1] == v - 1:
                out.append(Edit("adverb_placement", f"main:{w}", n, [v, n], f"main:{w}", [("move", n, n, v)]))
        # subordinate clause: intro ... S ADV V -> S V ADV. Only clause adverbs: focus and time adverbs
        # ('som används främst för', 'som används ofta') are fine after the verb.
        v = n + 1
        if w in CLAUSE_ADVERBS and v < len(tokens) and is_finite(tokens[v]) and tokens[v]["sent"] == t["sent"]:
            intro = [c for c in children(tokens, v) if tokens[c]["pos"] in ("SN", "HP") and c < n]
            if intro and v + 1 < len(tokens) and tokens[v + 1]["w"] not in PUNCT:
                out.append(Edit("adverb_placement", f"sub:{w}", n, [n, v], f"sub:{w}", [("move", n, n, v)]))
    return out


CLAUSE_ADVERBS = {"inte", "aldrig", "ej", "troligen", "förmodligen", "faktiskt", "egentligen", "verkligen",
                  "dock", "nog", "heller", "alltid"}

MODALS = {"kunna", "vilja", "skola", "måste", "böra", "få", "behöva", "låta"}


def rule_verb_form(tokens, lex, rng):
    """Wrong verb form in place of the correct one, using real forms of the same verb.

    finite->infinitive 'Hon sjunga i en kör'; infinitive->present after att/modal 'att läser';
    supine->past after ha 'har skrev'; supine without ha -> past participle slot is left alone.
    """
    out = []
    for i, t in enumerate(tokens):
        cls = form_class(t)
        if not cls or cls[0] != "VB" or not t["lemma"] or not t["w"].isalpha():
            continue
        prev = tokens[i - 1]["w"].lower() if i > 0 else ""
        prev_lemma = tokens[i - 1]["lemma"] if i > 0 else None
        target, sub = None, None
        if cls[1] in ("PRS", "PRT") and (t["rel"] == "ROOT" or any(tokens[c]["rel"] == "SS" for c in children(tokens, i))):
            target, sub = ("VB", "INF"), f"{cls[1].lower()}→inf"
        elif cls[1] == "INF" and (prev == "att" or prev_lemma in MODALS):
            target, sub = ("VB", "PRS"), "inf→prs"
        elif cls[1] == "SUP" and prev_lemma == "ha":
            target, sub = rng.choice([(("VB", "PRT"), "sup→prt"), (("VB", "INF"), "sup→inf")])
        if not target:
            continue
        new = lex.form(t["lemma"], target)
        if new and new != t["w"].lower():
            new = match_case(t["w"], new)
            out.append(Edit("verb_form", sub, i, [i], f"{t['w'].lower()}→{new.lower()}", [("replace", i, new)]))
    return out


CASE_SWAP = {"han": "honom", "hon": "henne", "jag": "mig", "du": "dig", "vi": "oss", "de": "dem",
             "honom": "han", "henne": "hon", "mig": "jag", "dig": "du", "oss": "vi", "dem": "de"}


def rule_pronoun(tokens, lex, rng):
    """Reflexive possessive replaced ('De sålde deras hus') or wrong pronoun case ('att dem hade')."""
    out = []
    for i, t in enumerate(tokens):
        w = t["w"].lower()
        f = feats(t)
        if t["pos"] == "PS" and w in ("sin", "sitt", "sina"):
            v = find_head(tokens, find_head(tokens, i) or i)
            subj = [c for c in children(tokens, v) if tokens[c]["rel"] == "SS"] if v is not None else []
            if not subj or "PLU" not in feats(tokens[subj[0]]):
                continue  # with a singular subject 'hans/hennes' is grammatical (just another referent)
            new = "deras"
            out.append(Edit("pronoun", "reflexive-possessive", i, [i], f"{w}→{new}",
                            [("replace", i, match_case(t["w"], new))]))
        elif t["pos"] == "PS" and w in ("hans", "hennes", "dess", "deras"):
            h = find_head(tokens, i)
            if h is None or tokens[h]["rel"] != "SS" or tokens[h]["pos"] != "NN":
                continue  # 'sin' is only certainly wrong inside the subject: 'Sin bror bor i Lund'
            f_h = feats(tokens[h])
            new = "sina" if "PLU" in f_h else "sitt" if "NEU" in f_h else "sin"
            out.append(Edit("pronoun", "reflexive-in-subject", i, [i], f"{w}→{new}",
                            [("replace", i, match_case(t["w"], new))]))
        elif t["pos"] == "PN" and w in CASE_SWAP and (("SUB" in f) != ("OBJ" in f)):
            new = CASE_SWAP[w]
            out.append(Edit("pronoun", "subject→object" if "SUB" in f else "object→subject", i, [i],
                            f"{w}→{new}", [("replace", i, match_case(t["w"], new))]))
    return out


PREP_CONFUSIONS = {"i": ["på"], "på": ["i", "till"], "till": ["för", "på"], "för": ["till", "på"],
                   "av": ["från", "med"], "från": ["av"], "om": ["på", "för"], "med": ["av", "på"],
                   "vid": ["på", "i"], "över": ["om", "på"], "efter": ["på"]}


def rule_preposition(tokens, lex, rng):
    """Common learner preposition confusions: 'vänta för bussen', 'bott på Sverige'."""
    out = []
    for i, t in enumerate(tokens):
        w = t["w"].lower()
        if t["pos"] != "PP" or t["rel"] == "PL" or w not in PREP_CONFUSIONS:
            continue
        if not any(tokens[c]["rel"] == "PA" for c in children(tokens, i)):
            continue  # must govern a complement
        new = rng.choice(PREP_CONFUSIONS[w])
        out.append(Edit("preposition", w, i, [i], f"{w}→{new}", [("replace", i, match_case(t["w"], new))]))
    return out


def rule_compound_split(tokens, lex, rng):
    """Compound written as two words: 'vinter jacka', 'tand borsten'."""
    out = []
    for i, t in enumerate(tokens):
        if t["pos"] not in ("NN", "JJ") or not t["comp"] or "+" not in t["comp"]:
            continue
        parts = t["comp"].split("+")
        if len(parts) != 2 or min(len(p) for p in parts) < 3 or "".join(parts) != t["w"].lower() \
                or not all(p.isalpha() for p in parts):
            continue
        first_pos = lex.word_pos[parts[0]].most_common(1)
        if not first_pos or first_pos[0][0] not in ("NN", "JJ", "AB", "PP", "RG"):
            continue  # 'kom+mun' is not a real compound boundary
        if min(lex.words[p] for p in parts) < 20:
            continue  # both halves must be common standalone words ('tand borsten'), not 'samman hang'
        new = match_case(t["w"], parts[0]) + " " + parts[1]
        out.append(Edit("compound_split", t["pos"].lower(), i, [i], f"{t['w'].lower()}→{new.lower()}",
                        [("replace", i, new)]))
    return out


def rule_missing_word(tokens, lex, rng):
    """A required word is left out: article, formal subject 'det', subject pronoun, or auxiliary 'har'."""
    out = []
    for i, t in enumerate(tokens):
        w = t["w"].lower()
        if i + 1 >= len(tokens) or tokens[i + 1]["w"] in PUNCT:
            continue  # deleting before punctuation leaves ', Herre Gud' or 'ord .'
        if t["pos"] == "DT" and t["rel"] == "DT" and w in ("en", "ett", "den", "det", "de"):
            h = find_head(tokens, i)
            if h is not None and h > i and tokens[h]["pos"] == "NN":
                out.append(Edit("missing_word", "article", i, [i, i + 1], f"-{w}", [("delete", i)]))
        elif t["rel"] == "FS" and w == "det":
            out.append(Edit("missing_word", "formal-subject", i, [i], "-det(FS)", [("delete", i)]))
        elif t["pos"] == "PN" and t["rel"] == "SS" and "SUB" in feats(t) and w in CASE_SWAP:
            out.append(Edit("missing_word", "subject-pronoun", i, [i], f"-{w}", [("delete", i)]))
        elif t["pos"] == "VB" and t["lemma"] == "ha" and is_finite(t) and i + 1 < len(tokens):
            sup = [c for c in children(tokens, i) if "SUP" in feats(tokens[c])]
            if sup and not any(tokens[c]["rel"] == "SS" and c > i for c in children(tokens, i)):
                out.append(Edit("missing_word", "auxiliary", i, [i, sup[0]], f"-{w}", [("delete", i)]))
    return out


LEXICAL_COMPARATIVES = {"senare", "tidigare", "vidare", "längre", "hellre", "snarare", "mera", "fler", "flera", "färre"}


def rule_extra_word(tokens, lex, rng):
    """A superfluous word: 'att' after a modal ('kan att komma') or 'mer' before a comparative ('mer större')."""
    out = []
    for i, t in enumerate(tokens):
        if t["pos"] == "VB" and "INF" in feats(t) and i > 0 and tokens[i - 1]["lemma"] in MODALS - {"låta"}:
            out.append(Edit("extra_word", "att-after-modal", i, [i - 1, i], "+att", [("insert", i, "att")]))
        elif t["pos"] == "JJ" and "KOM" in feats(t) and t["w"].isalpha() and i > 0 \
                and t["w"].lower() not in LEXICAL_COMPARATIVES and tokens[i - 1]["w"].lower() not in ("mer", "mindre"):
            out.append(Edit("extra_word", "double-comparative", i, [i], "+mer", [("insert", i, "mer")]))
    return out


PLURAL_SUFFIXES = ["ar", "or", "er"]


def rule_plural(tokens, lex, rng):
    """Wrong plural ending: 'medarbetarer', 'flickar', 'husar'."""
    out = []
    for i, t in enumerate(tokens):
        cls = form_class(t)
        if cls != ("NN", "PLU", "IND") or not t["lemma"] or not t["lemma"].isalpha() or len(t["lemma"]) < 3:
            continue
        lemma, w = t["lemma"].lower(), t["w"].lower()
        if lemma.endswith("meter") or not t["w"].isalpha():
            continue  # units ('30 meter') have zero plural and odd learner forms
        stem = lemma[:-1] if lemma[-1] in "ae" else lemma
        old_suffix = w[len(stem):] if w.startswith(stem) else None
        if old_suffix not in ("ar", "or", "er", "") or (old_suffix == "" and w != lemma):
            continue  # irregular plural (böcker, män, länder, medlemmar): an overgeneralization would look like a typo
        real = lex.all_forms(t["lemma"], "NN") | {w}
        options = [stem + s for s in PLURAL_SUFFIXES if stem + s not in real]
        if not options:
            continue
        new = rng.choice(options)
        out.append(Edit("plural", f"-{old_suffix or '0'}→-{new[len(stem):] or '0'}", i, [i],
                        f"{t['w'].lower()}→{new}", [("replace", i, match_case(t["w"], new))]))
    return out


RULES = [rule_gender, rule_agreement, rule_definiteness, rule_word_order, rule_adverb_placement,
         rule_verb_form, rule_pronoun, rule_preposition, rule_compound_split, rule_missing_word,
         rule_extra_word, rule_plural]


def all_candidates(tokens, lex, rng):
    out = []
    for rule in RULES:
        out.extend(rule(tokens, lex, rng))
    return out
