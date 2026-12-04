"""Unit tests for the corruption rules on hand-annotated sentences.

Run: python test_rules.py   (no test framework needed)
Each test checks that a rule proposes the exact corrupted text we expect, and that it does NOT fire
where the result would still be grammatical.
"""
import random

from rules import (Lexicon, apply_edit, render, rule_adverb_placement, rule_agreement, rule_compound_split,
                   rule_definiteness, rule_extra_word, rule_gender, rule_missing_word, rule_plural,
                   rule_preposition, rule_pronoun, rule_verb_form, rule_word_order)


def T(w, pos, msd, ref, head, rel, lemma=None, comp=None, tail=" ", sent=0):
    return {"w": w, "pos": pos, "msd": msd, "ref": ref, "head": head, "rel": rel, "lemma": lemma,
            "comp": comp, "tail": tail, "sent": sent}


def sent(*tokens):
    toks = [dict(t, id=k) for k, t in enumerate(tokens)]
    toks[-2]["tail"] = ""   # no space before the final punctuation
    toks[-1]["tail"] = ""
    return toks


# "Igår gick jag till affären."
IGAR = sent(
    T("Igår", "AB", "AB", 1, 2, "TA"),
    T("gick", "VB", "VB.PRT.AKT", 2, None, "ROOT", "gå"),
    T("jag", "PN", "PN.UTR.SIN.DEF.SUB", 3, 2, "SS"),
    T("till", "PP", "PP", 4, 2, "RA"),
    T("affären", "NN", "NN.UTR.SIN.DEF.NOM", 5, 4, "PA", "affär"),
    T(".", "MAD", "MAD", 6, 2, "IP"),
)
# "Det är synd att du inte kan komma."
SYND = sent(
    T("Det", "PN", "PN.NEU.SIN.DEF.SUB+OBJ", 1, 2, "FS"),
    T("är", "VB", "VB.PRS.AKT", 2, None, "ROOT", "vara"),
    T("synd", "NN", "NN.UTR.SIN.IND.NOM", 3, 2, "SP", "synd"),
    T("att", "SN", "SN", 4, 7, "UK"),
    T("du", "PN", "PN.UTR.SIN.DEF.SUB", 5, 7, "SS"),
    T("inte", "AB", "AB", 6, 7, "NA"),
    T("kan", "VB", "VB.PRS.AKT", 7, 2, "ES", "kunna"),
    T("komma", "VB", "VB.INF.AKT", 8, 7, "VG", "komma"),
    T(".", "MAD", "MAD", 9, 2, "IP"),
)
# "Han köpte ett stort hus."
HUS = sent(
    T("Han", "PN", "PN.UTR.SIN.DEF.SUB", 1, 2, "SS"),
    T("köpte", "VB", "VB.PRT.AKT", 2, None, "ROOT", "köpa"),
    T("ett", "DT", "DT.NEU.SIN.IND", 3, 5, "DT"),
    T("stort", "JJ", "JJ.POS.NEU.SIN.IND.NOM", 4, 5, "AT", "stor"),
    T("hus", "NN", "NN.NEU.SIN.IND.NOM", 5, 2, "OO", "hus"),
    T(".", "MAD", "MAD", 6, 2, "IP"),
)
# "Jag kan inte simma."
SIMMA = sent(
    T("Jag", "PN", "PN.UTR.SIN.DEF.SUB", 1, 2, "SS"),
    T("kan", "VB", "VB.PRS.AKT", 2, None, "ROOT", "kunna"),
    T("inte", "AB", "AB", 3, 2, "NA"),
    T("simma", "VB", "VB.INF.AKT", 4, 2, "VG", "simma"),
    T(".", "MAD", "MAD", 5, 2, "IP"),
)
# "Vi måste vänta på bussen."
VANTA = sent(
    T("Vi", "PN", "PN.UTR.PLU.DEF.SUB", 1, 2, "SS"),
    T("måste", "VB", "VB.PRS.AKT", 2, None, "ROOT", "måste"),
    T("vänta", "VB", "VB.INF.AKT", 3, 2, "VG", "vänta"),
    T("på", "PP", "PP", 4, 3, "OA"),
    T("bussen", "NN", "NN.UTR.SIN.DEF.NOM", 5, 4, "PA", "buss"),
    T(".", "MAD", "MAD", 6, 2, "IP"),
)
# "De sålde sitt hus."
SALDE = sent(
    T("De", "PN", "PN.UTR+NEU.PLU.DEF.SUB", 1, 2, "SS"),
    T("sålde", "VB", "VB.PRT.AKT", 2, None, "ROOT", "sälja"),
    T("sitt", "PS", "PS.NEU.SIN.DEF", 3, 4, "DT"),
    T("hus", "NN", "NN.NEU.SIN.IND.NOM", 4, 2, "OO", "hus"),
    T(".", "MAD", "MAD", 5, 2, "IP"),
)
# "Glöm inte tandborsten!"
TAND = sent(
    T("Glöm", "VB", "VB.IMP.AKT", 1, None, "ROOT", "glömma"),
    T("inte", "AB", "AB", 2, 1, "NA"),
    T("tandborsten", "NN", "NN.UTR.SIN.DEF.NOM", 3, 1, "OO", "tandborste", comp="tand+borsten"),
    T("!", "MAD", "MAD", 4, 1, "IP"),
)
# "Han har skrivit många böcker."
SKRIVIT = sent(
    T("Han", "PN", "PN.UTR.SIN.DEF.SUB", 1, 2, "SS"),
    T("har", "VB", "VB.PRS.AKT", 2, None, "ROOT", "ha"),
    T("skrivit", "VB", "VB.SUP.AKT", 3, 2, "VG", "skriva"),
    T("många", "JJ", "JJ.POS.UTR+NEU.PLU.IND+DEF.NOM", 4, 5, "DT", "mången"),
    T("böcker", "NN", "NN.UTR.PLU.IND.NOM", 5, 3, "OO", "bok"),
    T(".", "MAD", "MAD", 6, 2, "IP"),
)


def lexicon():
    lex = Lexicon()
    forms = [("affär", "NN.UTR.SIN.IND.NOM", "affär"), ("affär", "NN.UTR.SIN.DEF.NOM", "affären"),
             ("gå", "VB.INF.AKT", "gå"), ("gå", "VB.PRS.AKT", "går"), ("gå", "VB.PRT.AKT", "gick"),
             ("vara", "VB.INF.AKT", "vara"), ("kunna", "VB.INF.AKT", "kunna"), ("komma", "VB.PRS.AKT", "kommer"),
             ("stor", "JJ.POS.UTR.SIN.IND.NOM", "stor"), ("stor", "JJ.POS.NEU.SIN.IND.NOM", "stort"),
             ("stor", "JJ.POS.UTR+NEU.PLU.IND+DEF.NOM", "stora"), ("hus", "NN.NEU.SIN.DEF.NOM", "huset"),
             ("skriva", "VB.PRT.AKT", "skrev"), ("skriva", "VB.INF.AKT", "skriva"), ("bok", "NN.UTR.PLU.IND.NOM", "böcker"),
             ("bok", "NN.UTR.SIN.IND.NOM", "bok"), ("köpa", "VB.INF.AKT", "köpa"), ("sälja", "VB.INF.AKT", "sälja"),
             ("buss", "NN.UTR.SIN.IND.NOM", "buss"), ("vänta", "VB.PRS.AKT", "väntar")]
    for w in ("tand", "borsten"):
        lex.words[w] += 50
        lex.word_pos[w]["NN"] += 50
    for lemma, msd, w in forms:
        for _ in range(3):
            lex.add({"w": w, "pos": msd.split(".")[0], "msd": msd, "lemma": lemma})
    return lex


LEX = lexicon()


def outputs(rule, toks, seed=0):
    """Rendered text for every edit the rule proposes."""
    res = []
    for e in rule(toks, LEX, random.Random(seed)):
        new, marked, _ = apply_edit(toks, e, 1000)
        assert marked, f"{rule.__name__} marked nothing"
        res.append(render(new))
    return res


def check(rule, toks, expected, absent=()):
    got = outputs(rule, toks)
    for e in expected:
        assert e in got, f"{rule.__name__}: expected {e!r}, got {got}"
    for a in absent:
        assert a not in got, f"{rule.__name__}: should not produce {a!r}"


def test_word_order():
    check(rule_word_order, IGAR, ["Igår jag gick till affären."])
    assert outputs(rule_word_order, SIMMA) == []  # subject-first clause: nothing to invert
    assert outputs(rule_word_order, SYND) == []  # 'att du inte kan': adverb in between, inverting = 2 changes
    sjuk = sent(
        T("Han", "PN", "PN.UTR.SIN.DEF.SUB", 1, 2, "SS"),
        T("stannade", "VB", "VB.PRT.AKT", 2, None, "ROOT", "stanna"),
        T("hemma", "AB", "AB", 3, 2, "RA"),
        T("eftersom", "SN", "SN", 4, 6, "UK"),
        T("han", "PN", "PN.UTR.SIN.DEF.SUB", 5, 6, "SS"),
        T("var", "VB", "VB.PRT.AKT", 6, 2, "AA", "vara"),
        T("sjuk", "JJ", "JJ.POS.UTR.SIN.IND.NOM", 7, 6, "SP", "sjuk"),
        T(".", "MAD", "MAD", 8, 2, "IP"),
    )
    check(rule_word_order, sjuk, ["Han stannade hemma eftersom var han sjuk."])


def test_adverb_placement():
    check(rule_adverb_placement, SIMMA, ["Jag inte kan simma."])
    check(rule_adverb_placement, SYND, ["Det är synd att du kan inte komma."])


def test_gender():
    check(rule_gender, HUS, ["Han köpte en stort hus."])
    check(rule_gender, SALDE, ["De sålde sin hus."])


def test_agreement():
    seen = {outputs(rule_agreement, HUS, seed)[0] for seed in range(20)}  # one edit, random wrong form
    assert seen == {"Han köpte ett stor hus.", "Han köpte ett stora hus."}, seen


def test_definiteness():
    check(rule_definiteness, IGAR, ["Igår gick jag till affär."])
    check(rule_definiteness, HUS, [], absent=["Han köpte ett stort huset."])  # adjective in between: no
    check(rule_definiteness, VANTA, ["Vi måste vänta på buss."])


def test_verb_form():
    check(rule_verb_form, IGAR, ["Igår gå jag till affären."])
    check(rule_verb_form, SYND, ["Det vara synd att du inte kan komma.", "Det är synd att du inte kunna komma."])
    seen = {o for seed in range(20) for o in outputs(rule_verb_form, SKRIVIT, seed)}
    assert {"Han har skrev många böcker.", "Han har skriva många böcker."} <= seen, seen
    check(rule_verb_form, VANTA, ["Vi måste väntar på bussen."])


def test_pronoun():
    check(rule_pronoun, SALDE, ["De sålde deras hus."], absent=["De sålde hans hus."])
    check(rule_pronoun, IGAR, ["Igår gick mig till affären."])


def test_preposition():
    got = outputs(rule_preposition, IGAR)
    assert len(got) == 1 and got[0] in ("Igår gick jag för affären.", "Igår gick jag på affären."), got


def test_compound_split():
    check(rule_compound_split, TAND, ["Glöm inte tand borsten!"])


def test_missing_word():
    check(rule_missing_word, SYND, ["Är synd att du inte kan komma."])
    check(rule_missing_word, HUS, ["Han köpte stort hus."])
    check(rule_missing_word, SKRIVIT, ["Han skrivit många böcker."])
    check(rule_missing_word, IGAR, ["Igår gick till affären."])


def test_extra_word():
    check(rule_extra_word, VANTA, ["Vi måste att vänta på bussen."])
    assert outputs(rule_extra_word, SIMMA) == []  # 'inte' between modal and infinitive


def test_plural():
    assert outputs(rule_plural, SKRIVIT) == []  # irregular plural 'böcker': no candidate
    hastar = sent(
        T("Två", "RG", "RG.NOM", 1, 2, "DT"),
        T("hästar", "NN", "NN.UTR.PLU.IND.NOM", 2, 3, "SS", "häst"),
        T("sprang", "VB", "VB.PRT.AKT", 3, None, "ROOT", "springa"),
        T(".", "MAD", "MAD", 4, 3, "IP"),
    )
    seen = {o for seed in range(20) for o in outputs(rule_plural, hastar, seed)}
    assert seen == {"Två häster sprang.", "Två hästor sprang."}, seen


def test_marks_and_spacing():
    # Deleting before punctuation must not leave 'ord .'; moving must not create double spaces.
    for rule in (rule_word_order, rule_adverb_placement, rule_missing_word, rule_extra_word):
        for toks in (IGAR, SYND, HUS, SIMMA, VANTA, SKRIVIT):
            for text in outputs(rule, toks):
                assert "  " not in text and " ." not in text and text[0].isupper(), (rule.__name__, text)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
