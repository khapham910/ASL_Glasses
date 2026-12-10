"""Segmenter: committed letters into words, words into sentences.

A word ends when:
    early commit  the buffer is a vocabulary word that nothing can extend (MY)
    pause         word_pause seconds of no activity. Holding a committed
                  letter counts as activity, so a long hold (thinking, or
                  holding the last letter) does not end the word; the pause
                  starts when the hand lets go
    hand lost     no hand for hand_lost seconds
    manual        flush() is called (a key, for demos)

A sentence ends after sentence_pause seconds without a new letter.

The segmenter only stores raw pieces as signed. Merging and correction are
applied by correction.finalize, so the raw signing is never lost.
"""
from .correction import finalize
from .trie import Trie


class Segmenter:
    def __init__(self, trie, word_pause=1.2, sentence_pause=3.0, hand_lost=0.3,
                 use_early_commit=True, use_merge=True, use_correction=True):
        self.trie = trie
        self.word_pause = word_pause
        self.sentence_pause = sentence_pause
        self.hand_lost = hand_lost
        self.use_early_commit = use_early_commit
        self.use_merge = use_merge
        self.use_correction = use_correction
        self.buffer = ""          # letters of the word being signed
        self.node = trie.root     # trie position of the buffer (None = not in vocabulary)
        self.pieces = []          # finished raw words of the current sentence
        self.last_letter_t = None
        self.last_active_t = None # last letter commit, or last frame a letter was held
        self.no_hand_since = None

    # ---------- inputs ----------

    def add_letter(self, letter, t):
        events = []
        self.buffer += letter
        self.node = self.trie.step(self.node, letter)
        self.last_letter_t = self.last_active_t = t
        if (self.use_early_commit and Trie.is_word_node(self.node)
                and not Trie.can_extend_node(self.node)):
            events += self._end_word("early")
        return events

    def retract_last(self, letter):
        """Remove the last letter of the word in progress if it is `letter`.

        Used when J or Z is recognised: the hand rested in its start shape
        (I for J, D for Z) long enough for that shape to be written first.
        """
        if not self.buffer.endswith(letter):
            return False
        self.buffer = self.buffer[:-1]
        self.node = self.trie.walk(self.buffer)
        return True

    def tick(self, t, hand_present, holding=False):
        """Call every frame. Ends words and sentences on time.

        holding: a committed letter is still being held (counts as activity).
        """
        events = []
        if holding and self.last_active_t is not None:
            self.last_active_t = t
        if hand_present:
            self.no_hand_since = None
        elif self.no_hand_since is None:
            self.no_hand_since = t
        if self.buffer:
            hand_gone = (self.no_hand_since is not None
                         and t - self.no_hand_since >= self.hand_lost)
            if t - self.last_active_t >= self.word_pause:
                events += self._end_word("pause")
            elif hand_gone:
                events += self._end_word("hand_lost")
        if (self.pieces and not self.buffer and self.last_active_t is not None
                and t - self.last_active_t >= self.sentence_pause):
            events += self._end_sentence()
        return events

    def flush(self):
        """Manual end of word and sentence."""
        events = self._end_word("manual") if self.buffer else []
        if self.pieces:
            events += self._end_sentence()
        return events

    # ---------- outputs ----------

    def current_words(self):
        """Words of the current sentence after merging and correction."""
        return finalize(self.pieces, self.trie, self.use_merge, self.use_correction)

    def _end_word(self, reason):
        self.pieces.append(self.buffer)
        raw = self.buffer
        self.buffer, self.node = "", self.trie.root
        return [("word", raw, reason)]

    def _end_sentence(self):
        text = " ".join(self.current_words())
        raw = " ".join(self.pieces)
        self.pieces = []
        return [("sentence", text, raw)]

