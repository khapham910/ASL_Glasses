from word_assembly import Pipeline, Settings, Trie
from helpers import stream, spell

T = Trie(["MY", "NAME", "NAMES", "CAT", "CATALOG", "LETTER", "HELLO", "I", "IN", "IS"])


def run(segments, settings=None):
    p = Pipeline(T, settings)
    events = []
    for f in stream(segments):
        events += p.update(f)
    events += p.flush()
    return events


def sentence(events):
    return [e[1] for e in events if e[0] == "sentence"]


def words(events):
    return [(e[1], e[2]) for e in events if e[0] == "word"]


def test_my_name_kha():
    segs = spell("MY") + [(None, 0, 1.3)] + spell("NAME") + [(None, 0, 1.3)] + spell("KHA") + [(None, 0, 3.5)]
    ev = run(segs)
    assert sentence(ev) == ["MY NAME KHA"]
    assert words(ev)[0] == ("MY", "early")              # nothing can follow MY


def test_cat_waits_for_the_pause():
    ev = run(spell("CAT") + [("T", 0.95, 1.6)])        # keeps holding T, then flush
    assert ("CAT", "early") not in words(ev)


def test_pause_inside_catalog_is_repaired():
    segs = spell("CAT") + [(None, 0, 1.5)] + spell("ALOG") + [(None, 0, 3.5)]
    ev = run(segs)
    assert [w for w, _ in words(ev)] == ["CAT", "ALOG"]
    assert sentence(ev) == ["CATALOG"]


def test_missed_double_letter_is_corrected():
    ev = run(spell("LETER") + [(None, 0, 3.5)])
    assert sentence(ev) == ["LETTER"]
    ev = run(spell("LETER") + [(None, 0, 3.5)], Settings(use_correction=False))
    assert sentence(ev) == ["LETER"]


def test_bounce_writes_the_double_letter():
    # Hop enlarged from 0.35 to 0.55 palm, because the threshold is now 0.45.
    hop = lambda i, n: 300 + 55 * min(1.0, (i + 1) / 8)       # outward 0.55 palm, stays there
    segs = (spell("LE") + [("X", 0.4, 0.2), ("T", 0.95, 0.6), ("T", 0.95, 0.5, hop),
            ("X", 0.4, 0.2)] + spell("ER") + [(None, 0, 3.5)])
    ev = run(segs, Settings(use_correction=False))
    assert [e[1] for e in ev if e[0] == "letter"] == list("LETTER")
    assert sentence(ev) == ["LETTER"]


def test_motion_letter_goes_straight_in():
    p = Pipeline(T)
    ev = p.update({"t": 0.0, "hand": True, "motion_letter": "J", "lm_px": None})
    assert ("letter", "J") in ev


def letters(events):
    return "".join(e[1] for e in events if e[0] == "letter")


def test_hop_ending_on_low_confidence_adds_no_letter():
    # T is held, then the hand hops 0.55 palm but the model is only 0.50 sure
    # it still sees T (below start_conf 0.80). The hand then leaves.
    hop = lambda i, n: 300 + 55 * min(1.0, (i + 1) / 8)
    segs = [("T", 0.95, 0.6), ("T", 0.50, 0.5, hop), (None, 0, 3.5)]
    assert letters(run(segs)) == "T"
    # Same stream without the landing rule: the hop does write a second T.
    assert letters(run(segs, Settings(bounce_needs_landing=False))) == "TT"


def test_hop_ending_on_another_letter_adds_no_letter():
    # T is held, then a fast hop (4 frames, shorter than grace, so T stays held)
    # while the model already reads K. The hand then leaves.
    hop = lambda i, n: 300 + 55 * (i + 1) / n
    segs = [("T", 0.95, 0.6), ("K", 0.95, 4 / 30, hop), (None, 0, 3.5)]
    assert letters(run(segs)) == "T"
    assert letters(run(segs, Settings(bounce_needs_landing=False))) == "TT"


def test_hop_fires_once_it_lands_on_the_held_letter():
    # In the air (low confidence) during the hop, then lands on T at the new place.
    hop = lambda i, n: 300 + 55 * (i + 1) / n
    segs = [("T", 0.95, 0.6), ("T", 0.50, 0.3, hop), ("T", 0.95, 0.4, 355), (None, 0, 3.5)]
    assert letters(run(segs)) == "TT"


def test_two_hops_in_one_hold_write_one_extra_letter():
    hop1 = lambda i, n: 300 + 55 * min(1.0, (i + 1) / 8)
    hop2 = lambda i, n: 355 + 55 * min(1.0, (i + 1) / 8)
    segs = [("T", 0.95, 0.6), ("T", 0.95, 0.5, hop1), ("T", 0.95, 0.5, hop2), (None, 0, 3.5)]
    assert letters(run(segs)) == "TT"
    assert letters(run(segs, Settings(bounce_once_per_hold=False))) == "TTT"
