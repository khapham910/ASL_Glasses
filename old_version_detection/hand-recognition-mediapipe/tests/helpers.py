"""Build fake frame streams for tests, so nothing needs a camera."""
FPS = 30


def hand_points(wrist_x=300.0, palm=100.0):
    """21 points: wrist at (wrist_x, 400), middle finger base one palm length above."""
    pts = [[wrist_x, 400.0]] * 21
    pts = [list(p) for p in pts]
    pts[9] = [wrist_x, 400.0 - palm]
    return pts


def stream(segments, fps=FPS, start=0.0):
    """segments: list of (letter or None, conf, seconds[, wrist_x or callable(i, n)]).

    letter None means no hand in view.
    """
    frames, t = [], start
    for seg in segments:
        letter, conf, secs = seg[0], seg[1], seg[2]
        wx = seg[3] if len(seg) > 3 else 300.0
        n = max(1, round(secs * fps))
        for i in range(n):
            x = wx(i, n) if callable(wx) else wx
            if letter is None:
                frames.append({"t": round(t, 4), "hand": False})
            else:
                frames.append({"t": round(t, 4), "hand": True, "letter": letter,
                               "conf": conf, "lm_px": hand_points(x),
                               "handedness": "Right"})
            t += 1.0 / fps
    return frames


def spell(word, hold=0.6, gap=0.2, conf=0.95):
    """A word signed letter by letter, with short blurry transitions between letters."""
    segs = []
    for i, ch in enumerate(word):
        segs.append((ch, conf, hold))
        if i < len(word) - 1:
            segs.append(("X", 0.40, gap))   # transition: low confidence junk
    return segs
