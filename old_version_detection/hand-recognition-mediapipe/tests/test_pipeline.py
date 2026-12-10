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
    hop = lambda i, n: 300 + 35 * min(1.0, (i + 1) / 8)       # outward 0.35 palm, stays there
    segs = (spell("LE") + [("X", 0.4, 0.2), ("T", 0.95, 0.6), ("T", 0.95, 0.5, hop),
            ("X", 0.4, 0.2)] + spell("ER") + [(None, 0, 3.5)])
    ev = run(segs, Settings(use_correction=False))
    assert [e[1] for e in ev if e[0] == "letter"] == list("LETTER")
    assert sentence(ev) == ["LETTER"]


def test_motion_letter_goes_straight_in():
    p = Pipeline(T)
    ev = p.update({"t": 0.0, "hand": True, "motion_letter": "J", "lm_px": None})
    assert ("letter", "J") in ev
