"""Correction after a word ends.

Two separate jobs:

merge_pieces  repairs wrong word breaks. A pause in the middle of CATALOG
              gives [CAT, ALOG]. If a piece is not a word but joining it with
              the piece before gives a word (directly or after correction),
              the two are merged.

correct_word  repairs wrong letters, but only the mistakes this system is
              known to make. Candidates are generated from the signed word in
              two families and kept only if they are in the vocabulary:
                missed doubles  any number of letters doubled (COFE -> COFFEE),
                                because missing a double is the most common
                                expected mistake and can happen twice in a word
                R/U/V swap      exactly one swap (UERY -> VERY)
              The two families are not combined in one word: tested on the
              vocabulary, combining them made YOR ambiguous between YOU and
              YOUR. A candidate is used only when exactly one matches;
              otherwise the word is kept as signed, which protects names.
"""
from itertools import product

CONFUSABLE = {"R": "UV", "U": "RV", "V": "RU"}


MAX_MULTI_DOUBLE_LEN = 12   # longer words: one doubling only (2^n grows fast)


def double_candidates(word):
    """Every way of doubling one or more letters (COFE -> COFFE, COFEE, COFFEE, ...)."""
    if len(word) > MAX_MULTI_DOUBLE_LEN:
        return {word[:i + 1] + ch + word[i + 1:] for i, ch in enumerate(word)}
    out = {"".join(c * 2 if d else c for c, d in zip(word, mask))
           for mask in product((False, True), repeat=len(word))}
    out.discard(word)
    return out


def swap_candidates(word, confusable=CONFUSABLE):
    """Exactly one R/U/V letter swapped for one of the others."""
    return {word[:i] + alt + word[i + 1:]
            for i, ch in enumerate(word) for alt in confusable.get(ch, "")}


def candidates(word, confusable=CONFUSABLE):
    return double_candidates(word) | swap_candidates(word, confusable)


def correct_word(word, trie, confusable=CONFUSABLE):
    """Returns the corrected word (or the word itself if no single fix exists)."""
    if not word or word in trie:
        return word
    hits = sorted(c for c in candidates(word, confusable) if c in trie)
    return hits[0] if len(hits) == 1 else word


def _is_word_or_fixable(word, trie, use_correction):
    if word in trie:
        return True
    return use_correction and correct_word(word, trie) != word


def merge_pieces(pieces, trie, use_correction=True, max_back=2):
    """Merge a piece into the one(s) before it when that repairs a wrong break.

    Looks back up to max_back pieces, so a word cut twice (CAT | AL | OG) is
    also repaired. A merge needs at least one involved piece that is not a
    word, and the joined result must be a word (or fixable into one).
    """
    out = []
    for p in pieces:
        for k in range(min(max_back, len(out)), 0, -1):
            group = out[-k:] + [p]
            joined = "".join(group)
            some_bad = any(not _is_word_or_fixable(g, trie, use_correction) for g in group)
            if some_bad and _is_word_or_fixable(joined, trie, use_correction):
                out[-k:] = [joined]
                break
        else:
            out.append(p)
    return out


def finalize(pieces, trie, use_merge=True, use_correction=True):
    """Raw word pieces -> final words."""
    words = merge_pieces(pieces, trie, use_correction) if use_merge else list(pieces)
    if use_correction:
        words = [correct_word(w, trie) for w in words]
    return words
