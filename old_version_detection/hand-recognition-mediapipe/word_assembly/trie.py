"""Vocabulary as a prefix tree.

Each node is a dict from letter to child node. The key "$" marks that a
complete word ends at that node. The segmenter keeps its current node and
moves one step per committed letter, so no word is ever rescanned.
"""
END = "$"


class Trie:
    def __init__(self, words=()):
        self.root = {}
        self.size = 0
        for w in words:
            self.add(w)

    @classmethod
    def from_file(cls, path):
        with open(path, encoding="utf-8-sig") as f:
            words = [l.strip().upper() for l in f
                     if l.strip() and not l.lstrip().startswith("#")]
        return cls(words)

    def add(self, word):
        node = self.root
        for ch in word.upper():
            node = node.setdefault(ch, {})
        if END not in node:
            node[END] = True
            self.size += 1

    # stepping, used live by the segmenter
    def step(self, node, ch):
        """Child node for ch, or None if no vocabulary word continues this way."""
        if node is None:
            return None
        return node.get(ch)

    @staticmethod
    def is_word_node(node):
        return node is not None and END in node

    @staticmethod
    def can_extend_node(node):
        return node is not None and any(k != END for k in node)

    # whole word lookups, used by correction
    def walk(self, s):
        node = self.root
        for ch in s:
            node = self.step(node, ch)
            if node is None:
                return None
        return node

    def __contains__(self, word):
        return self.is_word_node(self.walk(word.upper()))
