"""Double letters: a quick hop outward while holding the same letter.

How signers mark a double letter (as observed by Kha): sign the letter, then
hop it a little outward, away from the body, and keep signing at the new
position. The hand does not come back.

Rule: while the same letter is held, if the wrist has moved outward by more
than out_thr palm lengths within the last window seconds, that is a bounce.
The movement is measured in pixels and then divided by the current palm
length. Dividing the position itself would turn a small change in palm
length (hand tilt, landmark noise) into a fake hop when the wrist is still.

After a bounce the history is cleared, so one hop counts once. With
once_per_hold (the default) no further bounce is accepted until arm() or
disarm() starts a new hold, because English has no triple letters.

Landing: update() takes same_letter. When it is False (the hand is still in
the air, or shows another letter), the frame is kept in the history but no
bounce fires. The bounce can fire on a later frame once the hand lands on
the held letter again.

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
    def __init__(self, out_thr=0.45, window=1.0, once_per_hold=True):
        self.out_thr = out_thr
        self.window = window
        self.once_per_hold = once_per_hold
        self.history = deque()     # (t, raw wrist x in pixels) while the letter is held
        self.fired = False         # a bounce already fired in this hold

    def arm(self):
        """Call when a letter is committed or repeated: start a fresh history."""
        self.history.clear()
        self.fired = False

    def disarm(self):
        self.history.clear()
        self.fired = False

    def update(self, wrist_x, palm, t, handedness=None, same_letter=True):
        """Feed one frame while the same letter is held. True on a bounce.

        same_letter False: remember the frame, but do not fire on it.
        """
        if not palm:
            return False
        self.history.append((t, wrist_x))
        while self.history and t - self.history[0][0] > self.window:
            self.history.popleft()
        if not same_letter or (self.once_per_hold and self.fired):
            return False
        sign = outward_sign(handedness)
        for _, old_x in self.history:
            shift = (wrist_x - old_x) / palm
            shift = shift * sign if sign else abs(shift)
            if shift > self.out_thr:
                self.history.clear()           # count this hop once
                self.history.append((t, wrist_x))
                self.fired = True
                return True
        return False
