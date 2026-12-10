"""Stabiliser: turns per frame letter predictions into one letter per sign.

A small state machine with three states:

    IDLE       nothing is being held
    CANDIDATE  a letter is clearly visible, the dwell timer is running
    COMMITTED  the letter has been written; the hand is still holding it

Guards against noise:
    start_conf / stop_conf  hysteresis: hard to start believing a letter,
                            hard to stop believing it
    dwell                   a letter must be held this long before it is written
    grace                   an interruption shorter than this is ignored
                            (in CANDIDATE: the timer keeps running;
                             in COMMITTED: the letter is not released)

While a letter is COMMITTED, frames that still show the same letter count as
holding even when the confidence dips (a turning hand often lowers it). Only a
different letter or no hand can release it. Otherwise a long hold with a
confidence dip would be released and written twice.

After a release, last_release holds (letter, seconds it was held). The hold
time is logged for analysis (do missed doubles show up as long holds?).
"""


class Stabiliser:
    def __init__(self, start_conf=0.80, stop_conf=0.60, dwell=0.40,
                 grace=0.15, motion_cooldown=0.50):
        self.start_conf = start_conf
        self.stop_conf = stop_conf
        self.dwell = dwell
        self.grace = grace
        self.motion_cooldown = motion_cooldown
        self.reset()

    def reset(self):
        self.state = "IDLE"
        self.letter = None          # the letter being timed or held
        self.since = None           # when the current candidate started
        self.other = None           # the interrupting reading, if any
        self.other_since = None     # when that interruption started
        self.cooldown_until = -1.0  # static letters ignored until then (after J/Z)
        self.committed_at = None    # when the held letter was committed
        self.last_release = None    # (letter, hold seconds) of the latest release

    @property
    def holding(self):
        """The committed letter the hand is still holding, else None."""
        return self.letter if self.state == "COMMITTED" else None

    def _is_same(self, letter, conf):
        if letter is None or letter != self.letter:
            return False
        return self.state == "COMMITTED" or conf >= self.stop_conf

    def _interrupted(self, letter, t):
        """Track an interruption. True once it has lasted longer than grace."""
        if self.other_since is None or self.other != letter:
            self.other, self.other_since = letter, t
        return t - self.other_since >= self.grace

    def update(self, letter, conf, t):
        """Feed one frame. letter is None when no hand is visible.

        Returns the letter on the frame it is committed, otherwise None.
        """
        if t < self.cooldown_until:
            return None

        if self.state == "IDLE":
            if letter is not None and conf >= self.start_conf:
                self.state, self.letter, self.since = "CANDIDATE", letter, t
                self.other = self.other_since = None
            return None

        if self._is_same(letter, conf):
            self.other = self.other_since = None
            if self.state == "CANDIDATE" and t - self.since >= self.dwell:
                self.state, self.committed_at = "COMMITTED", t
                return self.letter
            return None

        # A different letter, low confidence, or no hand.
        if not self._interrupted(letter, t):
            return None                       # too short so far: ignore it
        started = self.other_since
        if self.state == "COMMITTED":
            self.last_release = (self.letter, round(started - self.committed_at, 3))
        self.state, self.letter = "IDLE", None
        self.other = self.other_since = None
        if letter is not None and conf >= self.start_conf:
            # A real change to a new letter: its timer counts from when it appeared.
            self.state, self.letter, self.since = "CANDIDATE", letter, started
            if t - self.since >= self.dwell:
                self.state, self.committed_at = "COMMITTED", t
                return self.letter
        return None

    def commit_motion(self, letter, t):
        """A motion letter (J or Z) was recognised as one complete movement.

        It is written straight away. Static letters are ignored for a short
        cooldown, because the hand ends J looking like I and Z looking like D.
        """
        self.reset()
        self.cooldown_until = t + self.motion_cooldown
        return letter
