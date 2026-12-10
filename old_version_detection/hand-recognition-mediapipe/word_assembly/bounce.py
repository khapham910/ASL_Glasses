"""Double letters: a quick hop outward while holding the same letter.

How signers mark a double letter (as observed by Kha): sign the letter, then
hop it a little outward, away from the body, and keep signing at the new
position. The hand does not come back.

Rule: while the same letter is held, if the wrist has moved outward by more
than out_thr palm lengths within the last window seconds, that is a bounce.
After a bounce the history is cleared, so one hop counts once.

Kept deliberately loose, because the hop is not precise and hands jitter:
    only the net outward shift over a short window counts, not the exact path
    the up and down part of the hop is not required
    slow drift does not count: it has to happen within the window

Outward: the image is mirrored before MediaPipe, so the right hand moves
outward toward larger x and the left hand toward smaller x. If handedness is
unknown, either sideways direction counts.

Distances are in palm lengths (wrist to the base of the middle finger), so the
same hop gives the same number at any distance from the camera.
"""
import math
from collections import deque

WRIST, MIDDLE_MCP = 0, 9


def palm_length(lm_px):
    """Wrist to middle finger base, in pixels. Does not change with finger shape."""
    (x0, y0), (x1, y1) = lm_px[WRIST], lm_px[MIDDLE_MCP]
    return math.hypot(x1 - x0, y1 - y0)


def outward_sign(handedness):
    if handedness == "Right":
        return 1.0
    if handedness == "Left":
        return -1.0
    return 0.0          # unknown: use the size of the shift either way


class BounceDetector:
    def __init__(self, out_thr=0.30, window=0.6):
        self.out_thr = out_thr
        self.window = window
        self.history = deque()     # (t, wrist_x / palm) while the letter is held

    def arm(self):
        """Call when a letter is committed or repeated: start a fresh history."""
        self.history.clear()

    def disarm(self):
        self.history.clear()

    def update(self, wrist_x, palm, t, handedness=None):
        """Feed one frame while the same letter is held. True on a bounce."""
        if not palm:
            return False
        x = wrist_x / palm
        self.history.append((t, x))
        while self.history and t - self.history[0][0] > self.window:
            self.history.popleft()
        sign = outward_sign(handedness)
        for _, old_x in self.history:
            shift = (x - old_x) * sign if sign else abs(x - old_x)
            if shift > self.out_thr:
                self.history.clear()           # count this hop once
                self.history.append((t, x))
                return True
        return False
