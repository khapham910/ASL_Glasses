from word_assembly import BounceDetector


def feed(xs, palm=100.0, fps=30, hand="Right", detector=None):
    b = detector or BounceDetector()
    b.arm()
    return [b.update(x, palm, i / fps, hand) for i, x in enumerate(xs)]


def hop(start=300, size=55, frames=8, stay=10, jitter=0):
    """Quick outward shift, then the hand stays at the new place (with jitter).

    Default size 55 px at palm 100 is 0.55 palm lengths, above the 0.45 threshold.
    """
    xs = [start] * 5 + [start + size * (i + 1) / frames for i in range(frames)]
    xs += [start + size + (jitter if i % 2 else -jitter) for i in range(stay)]
    return xs


def test_outward_hop_is_one_bounce():
    assert feed(hop()).count(True) == 1


def test_hop_with_jitter_still_counts_once():
    assert feed(hop(jitter=3)).count(True) == 1


def test_hop_below_threshold_is_not_a_bounce():
    assert True not in feed(hop(size=40))          # 0.40 palm < 0.45


def test_small_jitter_alone_is_not_a_bounce():
    xs = [300 + (4 if i % 2 else -4) for i in range(40)]
    assert True not in feed(xs)


def test_slow_drift_is_not_a_bounce():
    # 0.3 palm per second for 3 s: 0.9 palm in total, twice the threshold,
    # but only 0.3 palm inside any 1.0 s window.
    xs = [300 + 1.0 * i for i in range(90)]
    assert True not in feed(xs)


def test_inward_move_is_not_a_bounce_for_known_hand():
    assert True not in feed(hop(size=-55), hand="Right")
    assert feed(hop(size=-55), hand="Left").count(True) == 1


def test_unknown_hand_accepts_either_side():
    assert feed(hop(size=-55), hand=None).count(True) == 1


def test_same_hop_far_away_gives_same_result():
    near = feed(hop(start=300, size=55), palm=100)
    far = feed(hop(start=150, size=27.5), palm=50)
    assert near.count(True) == far.count(True) == 1


def test_palm_change_with_still_wrist_is_not_a_bounce():
    # Wrist stays at x=600 while the palm looks 130 px, then 120 px.
    # The old formula (position / palm) saw 600/120 - 600/130 = 0.38 palm.
    for thr in (0.45, 0.30):
        b = BounceDetector(out_thr=thr)
        b.arm()
        palms = [130.0] * 10 + [130 - 10 * (i + 1) / 5 for i in range(5)] + [120.0] * 15
        out = [b.update(600.0, p, i / 30, "Right") for i, p in enumerate(palms)]
        assert True not in out


def test_two_hops_in_one_hold_are_one_bounce():
    # Used to be test_two_hops_are_two_bounces. English has no triple letters,
    # so a second hop in the same hold is ignored.
    xs = hop() + [x + 55 for x in hop()[5:]]
    assert feed(xs).count(True) == 1


def test_two_hops_count_twice_when_once_per_hold_is_off():
    xs = hop() + [x + 55 for x in hop()[5:]]
    assert feed(xs, detector=BounceDetector(once_per_hold=False)).count(True) == 2


def test_arm_allows_a_new_bounce():
    b = BounceDetector()
    b.arm()
    first = [b.update(x, 100.0, i / 30, "Right") for i, x in enumerate(hop())]
    assert first.count(True) == 1
    b.arm()                                         # new letter committed
    t0 = len(first) / 30
    second = [b.update(x, 100.0, t0 + i / 30, "Right") for i, x in enumerate(hop(start=355))]
    assert second.count(True) == 1


def test_disarm_also_resets_once_per_hold():
    b = BounceDetector()
    b.arm()
    assert [b.update(x, 100.0, i / 30, "Right") for i, x in enumerate(hop())].count(True) == 1
    b.disarm()
    t0 = 1.0
    assert [b.update(x, 100.0, t0 + i / 30, "Right")
            for i, x in enumerate(hop(start=355))].count(True) == 1


def test_no_fire_while_not_landed_then_fires_on_landing():
    b = BounceDetector()
    b.arm()
    xs = hop()
    landing = 5 + 8 + 3                             # hop ends at frame 13, lands 3 frames later
    out = [b.update(x, 100.0, i / 30, "Right", same_letter=(i < 5 or i >= landing))
           for i, x in enumerate(xs)]
    assert out.count(True) == 1
    assert out.index(True) == landing


def test_not_landed_does_not_use_up_the_allowance():
    b = BounceDetector()
    b.arm()
    out = [b.update(x, 100.0, i / 30, "Right", same_letter=False) for i, x in enumerate(hop())]
    assert True not in out
    assert b.fired is False
