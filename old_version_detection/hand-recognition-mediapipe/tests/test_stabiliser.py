from word_assembly import Stabiliser
from helpers import stream


def run(segments, **kw):
    s = Stabiliser(**kw)
    out = []
    for f in stream(segments):
        r = s.update(f.get("letter"), f.get("conf", 0.0), f["t"])
        if r:
            out.append((r, round(f["t"], 2)))
    return out


def test_held_letter_is_written_once():
    assert run([("H", 0.95, 2.0)]) == [("H", 0.4)]


def test_too_short_letter_is_not_written():
    assert run([("H", 0.95, 0.25), (None, 0, 0.5)]) == []


def test_one_frame_glitch_while_holding_gives_no_double():
    out = run([("H", 0.95, 0.6), ("U", 0.9, 1 / 30), ("H", 0.95, 0.6)])
    assert [l for l, _ in out] == ["H"]


def test_glitch_during_candidate_does_not_reset_timer():
    out = run([("H", 0.95, 0.2), ("U", 0.9, 1 / 30), ("H", 0.95, 0.5)])
    assert out == [("H", 0.4)]


def test_real_release_then_same_letter_again_is_two_letters():
    out = run([("H", 0.95, 0.6), (None, 0, 0.3), ("H", 0.95, 0.6)])
    assert [l for l, _ in out] == ["H", "H"]


def test_change_to_new_letter_counts_from_when_it_appeared():
    out = run([("H", 0.95, 0.6), ("E", 0.95, 0.6)])
    assert [l for l, _ in out] == ["H", "E"]
    assert abs(out[1][1] - 1.0) < 0.05          # E appeared at 0.6, written 0.4 s later


def test_hysteresis_wobble_around_start_threshold_does_not_flicker():
    segs = [("H", c, 1 / 30) for c in [0.82, 0.79, 0.81, 0.78, 0.81, 0.79] * 4]
    assert [l for l, _ in run(segs)] == ["H"]


def test_low_confidence_never_starts_a_letter():
    assert run([("H", 0.7, 2.0)]) == []


def test_motion_letter_then_cooldown_ignores_end_shape():
    s = Stabiliser()
    assert s.commit_motion("J", 1.0) == "J"
    # J ends looking like I: ignored during the cooldown
    assert s.update("I", 0.95, 1.2) is None
    assert s.update("I", 0.95, 1.45) is None
