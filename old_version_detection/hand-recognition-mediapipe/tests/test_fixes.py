"""Tests for the fixes from the December 2 review."""
from word_assembly import Pipeline, Settings, Trie, Stabiliser
from helpers import stream, spell

T = Trie(["MY", "NAME", "CAT", "CATALOG", "LETTER", "JAZZ", "JOB", "I", "IN", "IS", "HI"])


def run(segments, settings=None, extra=None):
    p = Pipeline(T, settings)
    events = []
    for f in stream(segments):
        if extra and f["t"] in extra:
            f = dict(f, **extra[f["t"]])
        events += p.update(f)
    events += p.flush()
    return events


def letters(ev):
    out = []
    for e in ev:
        if e[0] == "letter":
            out.append(e[1])
        elif e[0] == "retract":
            out.pop()
    return "".join(out)


def sentence(ev):
    return [e[1] for e in ev if e[0] == "sentence"]


def test_long_hold_in_the_middle_does_not_end_the_word():
    segs = spell("CA") + [("X", 0.4, 0.2), ("T", 0.95, 2.5), ("X", 0.4, 0.2)] + spell("ALOG") + [(None, 0, 3.5)]
    ev = run(segs, Settings(use_merge=False))      # without merge, so the word must stay whole by itself
    assert [e[1] for e in ev if e[0] == "word"] == ["CATALOG"]


def test_confidence_dip_while_holding_does_not_double_the_letter():
    segs = [("H", 0.95, 0.6), ("H", 0.5, 0.4), ("H", 0.95, 0.6), (None, 0, 3.5)]
    assert letters(run(segs)) == "H"


def test_release_event_reports_hold_time():
    ev = run([("H", 0.95, 1.0), (None, 0, 3.5)])
    rel = [e for e in ev if e[0] == "release"]
    assert rel and rel[0][1] == "H" and 0.5 < rel[0][2] < 0.7


def test_start_shape_before_j_is_removed():
    # I held long enough to be written, then the J movement is recognised
    frames = stream([("I", 0.95, 0.7)])
    p = Pipeline(T)
    ev = []
    for f in frames:
        ev += p.update(f)
    ev += p.update({"t": 0.9, "hand": True, "motion_letter": "J"})
    assert letters(ev) == "J"
    assert ("retract", "I") in ev


def test_old_i_is_not_removed_by_a_later_j():
    p = Pipeline(T, Settings(word_pause=5, sentence_pause=6))
    ev = []
    for f in stream([("I", 0.95, 0.7), (None, 0, 2.5)]):
        ev += p.update(f)
    ev += p.update({"t": 3.3, "hand": True, "motion_letter": "J"})
    assert letters(ev) == "IJ"


def test_bounce_then_blur_gives_two_letters_not_three():
    # Hop of 0.55 palm, above the 0.45 bounce threshold.
    hop = lambda i, n: 300 + 55 * min(1.0, (i + 1) / 8)
    held_and_hop = [("T", 0.95, 0.6), ("T", 0.95, 0.3, hop)]
    # The hop itself really is a bounce: the second T is written before the blur.
    assert letters(run(held_and_hop)) == "TT"
    segs = held_and_hop + [
            ("X", 0.4, 0.2, 355),                      # shape blurs after the hop: released
            ("T", 0.95, 0.6, 355), (None, 0, 3.5)]      # same T seen again at the new place
    assert letters(run(segs)) == "TT"
