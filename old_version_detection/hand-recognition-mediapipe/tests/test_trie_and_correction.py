from word_assembly import Trie, candidates, correct_word, merge_pieces, finalize

T = Trie(["MY", "NAME", "NAMES", "CAT", "CATALOG", "LETTER", "VERY", "HELLO", "ROOTED", "VOTED"])


def test_trie_questions():
    assert "CAT" in T and "CATA" not in T
    assert T.is_word_node(T.walk("MY")) and not T.can_extend_node(T.walk("MY"))
    assert T.is_word_node(T.walk("CAT")) and T.can_extend_node(T.walk("CAT"))
    assert T.walk("KHA") is None


def test_candidates_for_leter():
    c = candidates("LETER")
    assert {"LLETER", "LEETER", "LETTER", "LETEER", "LETERR", "LETEU", "LETEV"} <= c
    assert len(c) == 2 ** 5 - 1 + 2          # every doubling combination + 2 swaps


def test_several_missed_doubles_are_repaired():
    t = Trie(["COFFEE", "TOMORROW", "SORRY"])
    assert correct_word("COFE", t) == "COFFEE"


def test_double_and_swap_are_not_combined():
    t = Trie(["TOMORROW", "YOU", "YOUR"])
    assert correct_word("TOMOUOW", t) == "TOMOUOW"   # needs a double AND a swap: kept
    assert correct_word("YOR", t) == "YOU"           # one swap R->U


def test_corrections():
    assert correct_word("LETER", T) == "LETTER"     # missed double letter
    assert correct_word("UERY", T) == "VERY"        # U/V confusion
    assert correct_word("HELO", T) == "HELLO"
    assert correct_word("HELLO", T) == "HELLO"      # already right
    assert correct_word("KHA", T) == "KHA"          # name: kept as signed


def test_two_possible_fixes_means_no_guess():
    assert correct_word("ROTED", T) == "ROTED"      # ROOTED or VOTED: keep


def test_merge_repairs_a_wrong_break():
    assert merge_pieces(["CAT", "ALOG"], T) == ["CATALOG"]
    assert merge_pieces(["LET", "ER"], T) == ["LETER"]
    assert finalize(["LET", "ER"], T) == ["LETTER"]


def test_merge_leaves_real_words_alone():
    assert merge_pieces(["MY", "NAME"], T) == ["MY", "NAME"]
    assert merge_pieces(["MY", "NAME", "KHA"], T) == ["MY", "NAME", "KHA"]


def test_word_cut_twice_is_repaired():
    assert merge_pieces(["CAT", "AL", "OG"], T) == ["CATALOG"]
    assert merge_pieces(["MY", "CAT", "ALOG"], T) == ["MY", "CATALOG"]


def test_switches_for_with_versus_without():
    assert finalize(["CAT", "ALOG"], T, use_merge=False) == ["CAT", "ALOG"]
    assert finalize(["LETER"], T, use_correction=False) == ["LETER"]
