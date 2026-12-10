"""Every phrase in phrases.txt, signed with all double letters missed (no bounce),
must still come out right thanks to the vocabulary and correction.

Skipped: phrases with J or Z (motion letters, not simulated here) and names
with double letters (ANNA), which no dictionary can repair."""
import os
import re
import pytest
from word_assembly import Pipeline, Trie
from helpers import stream, spell

HERE = os.path.dirname(os.path.dirname(__file__))
VOCAB = os.path.join(HERE, "word_assembly", "vocabulary.txt")
PHRASES = os.path.join(HERE, "word_assembly", "phrases.txt")
T = Trie.from_file(VOCAB)
phrases = [l.strip() for l in open(PHRASES) if l.strip() and not l.startswith("#")]
testable = [p for p in phrases if not re.search("[JZ]", p) and "ANNA" not in p]


def collapse_doubles(w):
    return re.sub(r"(.)\1", r"\1", w)


def doubles(w):
    return len(re.findall(r"(.)\1", w))


# Words with two missed doubles (COFFEE) are repaired too, since correction
# can undo several missed doubles in one word.
cases = testable


@pytest.mark.parametrize("phrase", cases)
def test_phrase_survives_missed_doubles(phrase):
    segs = []
    for w in phrase.split():
        segs += spell(collapse_doubles(w)) + [(None, 0, 1.3)]
    segs += [(None, 0, 3.5)]
    p = Pipeline(T)
    events = []
    for f in stream(segs):
        events += p.update(f)
    events += p.flush()
    assert [e[1] for e in events if e[0] == "sentence"] == [phrase]
