"""Run this after editing vocabulary.txt.

For every vocabulary word, simulate each mistake the system is known to make
(any missed doubles, or one R/U/V swap). Each mistake must either be repaired
back to the right word or left alone, never turned into a different word.
"""
import os
from itertools import combinations
import pytest
from word_assembly import Trie, correct_word
from word_assembly.correction import swap_candidates

HERE = os.path.dirname(os.path.dirname(__file__))
T = Trie.from_file(os.path.join(HERE, "word_assembly", "vocabulary.txt"))
WORDS = [l.strip().upper() for l in open(os.path.join(HERE, "word_assembly", "vocabulary.txt"))
         if l.strip() and not l.startswith("#")]


def missed_doubles(w):
    idx = [i for i in range(1, len(w)) if w[i] == w[i - 1]]
    return {"".join(c for i, c in enumerate(w) if i not in sub)
            for r in range(1, len(idx) + 1) for sub in combinations(idx, r)}


@pytest.mark.parametrize("word", WORDS)
def test_mistakes_never_become_another_word(word):
    for m in missed_doubles(word) | swap_candidates(word):
        assert m not in T, f"{word}: the mistake {m} is itself a vocabulary word"
        assert correct_word(m, T) in (word, m), f"{word}: {m} was corrected to the wrong word"


@pytest.mark.parametrize("word", WORDS)
def test_missed_doubles_are_repaired(word):
    for m in missed_doubles(word):
        assert correct_word(m, T) == word
