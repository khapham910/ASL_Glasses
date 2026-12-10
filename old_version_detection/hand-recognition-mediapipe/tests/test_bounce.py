from word_assembly import BounceDetector


def feed(xs, palm=100.0, fps=30, hand="Right"):
    b = BounceDetector()
    b.arm()
    return [b.update(x, palm, i / fps, hand) for i, x in enumerate(xs)]


def hop(start=300, size=35, frames=8, stay=10, jitter=0):
    """Quick outward shift, then the hand stays at the new place (with jitter)."""
    xs = [start] * 5 + [start + size * (i + 1) / frames for i in range(frames)]
    xs += [start + size + (jitter if i % 2 else -jitter) for i in range(stay)]
    return xs


def test_outward_hop_is_one_bounce():
    assert feed(hop()).count(True) == 1


def test_hop_with_jitter_still_counts_once():
    assert feed(hop(jitter=3)).count(True) == 1


def test_small_jitter_alone_is_not_a_bounce():
    xs = [300 + (4 if i % 2 else -4) for i in range(40)]
    assert True not in feed(xs)


def test_slow_drift_is_not_a_bounce():
    xs = [300 + 1.0 * i for i in range(60)]       # 0.3 palm per second
    assert True not in feed(xs)


def test_inward_move_is_not_a_bounce_for_known_hand():
    assert True not in feed(hop(size=-35), hand="Right")
    assert feed(hop(size=-35), hand="Left").count(True) == 1


def test_unknown_hand_accepts_either_side():
    assert feed(hop(size=-35), hand=None).count(True) == 1


def test_same_hop_far_away_gives_same_result():
    near = feed(hop(start=300, size=35), palm=100)
    far = feed(hop(start=150, size=17.5), palm=50)
    assert near.count(True) == far.count(True) == 1


def test_two_hops_are_two_bounces():
    xs = hop() + [x + 35 for x in hop()[5:]]
    assert feed(xs).count(True) == 2
