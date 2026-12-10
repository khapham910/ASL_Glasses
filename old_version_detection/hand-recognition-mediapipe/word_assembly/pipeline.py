"""The full letters to sentence pipeline, frame in, events out.

Used two ways with exactly the same code:
    live      app.py feeds camera frames
    replay    replay_clip() feeds a recorded clip (recordings/clips/*.jsonl)

A frame is a dict:
    {"t": seconds, "hand": bool, "letter": "H", "conf": 0.93,
     "lm_px": [[x, y] * 21], "handedness": "Right" or "Left",
     "motion_letter": "J" (optional)}

Events returned by update():
    ("letter", "H")
    ("retract", "I")                   start shape removed because J/Z followed
    ("release", "H", hold_seconds)     a committed letter was let go (for analysis)
    ("word", raw_piece, reason)        reason: early, pause, hand_lost, manual
    ("sentence", final_text, raw_text)

Every component can be switched off in Settings, for the with versus without
comparisons of RQ1.
"""
import json
from dataclasses import dataclass, asdict

from .stabiliser import Stabiliser
from .bounce import BounceDetector, palm_length, WRIST
from .segmenter import Segmenter
from .trie import Trie


@dataclass
class Settings:
    # stabiliser
    start_conf: float = 0.80
    stop_conf: float = 0.60
    dwell: float = 0.40
    grace: float = 0.15
    motion_cooldown: float = 0.50
    primer_window: float = 2.0     # J/Z: remove the start shape if written this recently
    # bounce (palm lengths, seconds)
    use_bounce: bool = True
    # bounce_out and bounce_window were tuned on 3 clips of one signer (Kha),
    # so they are tuning values, not general results.
    bounce_out: float = 0.45       # outward shift that counts as a hop
    bounce_window: float = 1.0     # the shift must happen within this time
    bounce_once_per_hold: bool = True   # at most one bounce per held letter
    bounce_needs_landing: bool = True   # fire only on a frame showing the held letter
    bounce_suppress: float = 0.8   # after a bounce, ignore a re-commit of the same letter
    # segmenter
    word_pause: float = 1.2
    sentence_pause: float = 3.0
    hand_lost: float = 0.3
    use_early_commit: bool = True
    use_merge: bool = True
    use_correction: bool = True


# The static shape the hand starts in before drawing J or Z.
PRIMERS = {"J": "I", "Z": "D"}


class Pipeline:
    def __init__(self, trie, settings=None):
        self.s = settings or Settings()
        s = self.s
        self.trie = trie
        self.stab = Stabiliser(s.start_conf, s.stop_conf, s.dwell, s.grace, s.motion_cooldown)
        self.bounce = BounceDetector(s.bounce_out, s.bounce_window, s.bounce_once_per_hold)
        self.seg = Segmenter(trie, s.word_pause, s.sentence_pause, s.hand_lost,
                             s.use_early_commit, s.use_merge, s.use_correction)
        self.last_commit = (None, -1e9)        # (letter, time) of the last written letter
        self.suppress = (None, -1e9)           # (letter, until) after a bounce

    @classmethod
    def from_vocabulary(cls, path, settings=None):
        return cls(Trie.from_file(path), settings)

    def _letter(self, letter, t):
        self.last_commit = (letter, t)
        return [("letter", letter)] + self.seg.add_letter(letter, t)

    def update(self, frame):
        t = frame["t"]
        hand = bool(frame.get("hand"))
        events = []

        motion = frame.get("motion_letter")
        if motion:
            primer = PRIMERS.get(motion)
            last, last_t = self.last_commit
            if primer and last == primer and t - last_t <= self.s.primer_window:
                if self.seg.retract_last(primer):
                    events.append(("retract", primer))
            self.stab.commit_motion(motion, t)
            self.bounce.disarm()
            events += self._letter(motion, t)
        else:
            letter = frame.get("letter") if hand else None
            conf = frame.get("conf", 0.0) if hand else 0.0
            self.stab.last_release = None
            committed = self.stab.update(letter, conf, t)
            if self.stab.last_release:
                events.append(("release",) + self.stab.last_release)
            wrist_x = frame["lm_px"][WRIST][0] if hand and frame.get("lm_px") else None
            s_letter, s_until = self.suppress
            if committed and committed == s_letter and t <= s_until:
                committed = None           # the same hop already wrote this letter
                self.bounce.arm()
            if committed:
                events += self._letter(committed, t)
                self.bounce.arm()
            elif self.s.use_bounce and self.stab.holding and wrist_x is not None:
                landed = (not self.s.bounce_needs_landing
                          or (letter == self.stab.holding and conf >= self.s.start_conf))
                if self.bounce.update(wrist_x, palm_length(frame["lm_px"]), t,
                                      frame.get("handedness"), same_letter=landed):
                    events += self._letter(self.stab.holding, t)
                    self.suppress = (self.stab.holding, t + self.s.bounce_suppress)
            if not self.stab.holding:
                self.bounce.disarm()

        events += self.seg.tick(t, hand, holding=self.stab.holding is not None)
        return events

    def flush(self):
        return self.seg.flush()

    def display(self):
        """What to show on screen: finished words of this sentence, and the word in progress."""
        return " ".join(self.seg.current_words()), self.seg.buffer


def read_clip(path):
    header, frames = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["type"] == "clip":
                header = row
            elif row["type"] == "frame":
                frames.append(row)
    return header, frames


def replay_clip(path, trie, settings=None):
    """Run a recorded clip through the pipeline.

    Returns (target phrase, output text, all events). Any word or sentence still
    open at the end of the clip is flushed, as if the signer stopped.
    """
    header, frames = read_clip(path)
    pipe = Pipeline(trie, settings)
    events = []
    for fr in frames:
        events += pipe.update(fr)
    events += pipe.flush()
    sentences = [e[1] for e in events if e[0] == "sentence"]
    return header["phrase"], " ".join(sentences), events
