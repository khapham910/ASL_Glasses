import random

from word_assembly.metrics import levenshtein, align, cer, wer, edit_counts


def test_levenshtein_basic():
    assert levenshtein("LOVCE", "LOVE") == 1
    assert levenshtein("MORNIMNG", "MORNING") == 1
    assert levenshtein("", "ABC") == 3
    assert levenshtein("ABC", "") == 3
    assert levenshtein("COFFEE", "COFFEE") == 0
    assert levenshtein("", "") == 0
    assert levenshtein("KHA", "KAH") == 2


def test_levenshtein_word_lists():
    assert levenshtein(["I", "LOVE", "COFFEE"], ["I", "LOVCE", "COFFEE"]) == 1
    assert levenshtein(["MY", "NAME", "KHA"], ["MY", "NAMEKHA"]) == 2
    assert levenshtein(["HELLO"], ["HELLO"]) == 0


def test_cer_and_wer_example():
    assert cer("I LOVE COFFEE", "I LOVCE COFFEE") == 1 / 13
    assert wer("I LOVE COFFEE", "I LOVCE COFFEE") == 1 / 3


def test_empty_reference_gives_none():
    assert cer("", "ABC") is None
    assert cer("   ", "ABC") is None
    assert wer("", "ABC") is None
    assert wer("  ", "") is None


def test_spaces_count_in_cer():
    assert cer("MY NAME", "MYNAME") == 1 / 7
    assert wer("MY NAME", "MYNAME") == 1.0


def test_whitespace_is_collapsed():
    assert cer("  I  LOVE   COFFEE ", "I LOVE COFFEE") == 0.0
    assert cer("I LOVE COFFEE", "I\tLOVE\n COFFEE  ") == 0.0
    assert wer(" I  LOVE COFFEE", "I LOVE   COFFEE ") == 0.0


def test_case_is_not_changed():
    assert cer("LOVE", "love") == 1.0


def test_align_love_lovce_has_one_insert_of_c():
    path = align("LOVE", "LOVCE")
    ins = [step for step in path if step[0] == "ins"]
    assert ins == [("ins", None, "C")]
    assert [s for s in path if s[0] != "ok"] == ins


def test_align_ops_and_items():
    assert align("", "AB") == [("ins", None, "A"), ("ins", None, "B")]
    assert align("AB", "") == [("del", "A", None), ("del", "B", None)]
    assert align("AB", "AC") == [("ok", "A", "A"), ("sub", "B", "C")]


def test_align_is_deterministic_on_ties():
    # "AB" vs "BA": distance 2, several optimal paths. Diagonal is preferred.
    assert align("AB", "BA") == [("sub", "A", "B"), ("sub", "B", "A")]
    assert align("AB", "BA") == align("AB", "BA")


def test_edit_counts():
    assert edit_counts("LOVE", "LOVCE") == {"sub": 0, "ins": 1, "del": 0, "ok": 4}
    assert edit_counts(["I", "LOVE", "COFFEE"], ["I", "LOVCE", "COFFEE"]) == \
        {"sub": 1, "ins": 0, "del": 0, "ok": 2}


def test_align_matches_levenshtein_on_random_pairs():
    rng = random.Random(12345)
    for _ in range(300):
        a = "".join(rng.choice("ABC ") for _ in range(rng.randint(0, 9)))
        b = "".join(rng.choice("ABC ") for _ in range(rng.randint(0, 9)))
        path = align(a, b)
        assert sum(1 for op, _, _ in path if op != "ok") == levenshtein(a, b)
        # the path rebuilds both sequences
        assert "".join(r for _, r, _ in path if r is not None) == a
        assert "".join(h for _, _, h in path if h is not None) == b
