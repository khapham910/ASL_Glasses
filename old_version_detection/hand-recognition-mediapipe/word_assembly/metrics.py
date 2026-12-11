"""Error rates for comparing the pipeline output with the target sentence.

Both rates count the smallest number of edits (substitute, insert, delete)
that turn the reference (what was signed) into the hypothesis (what the
pipeline wrote), then divide by the length of the reference.

CER, character error rate: the edits are single characters, spaces included.
WER, word error rate: the edits are whole words.

Example: reference "I LOVE COFFEE", hypothesis "I LOVCE COFFEE".
One extra letter C was inserted, so the character distance is 1 and the
reference has 13 characters: CER = 1/13, about 0.077. At word level LOVE
became LOVCE, one wrong word out of 3: WER = 1/3, about 0.333.

A rate can go above 1.0 when the hypothesis is much longer than the
reference. Pure Python, standard library only.
"""


def _table(ref, hyp):
    """Full dynamic programming table of edit distances between prefixes."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j - 1] + cost,   # ok or substitute
                          d[i - 1][j] + 1,          # delete a reference item
                          d[i][j - 1] + 1)          # insert a hypothesis item
    return d


def levenshtein(a, b) -> int:
    """Edit distance between two sequences (strings or lists of words), unit costs."""
    a, b = list(a), list(b)
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j - 1] + cost, prev[j] + 1, cur[j - 1] + 1)
        prev = cur
    return prev[-1]


def align(ref, hyp):
    """One optimal edit path from ref to hyp, in reading order.

    Returns a list of (op, ref_item, hyp_item) with op one of "ok", "sub",
    "ins", "del". For "ins" ref_item is None, for "del" hyp_item is None.
    The number of non "ok" steps equals levenshtein(ref, hyp).

    Ties are broken the same way every time: walking back from the end of
    both sequences, the diagonal step (ok or sub) is taken first when it is
    on an optimal path, then a deletion, then an insertion.
    """
    ref, hyp = list(ref), list(hyp)
    d = _table(ref, hyp)
    i, j = len(ref), len(hyp)
    path = []
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            same = ref[i - 1] == hyp[j - 1]
            if d[i][j] == d[i - 1][j - 1] + (0 if same else 1):
                path.append(("ok" if same else "sub", ref[i - 1], hyp[j - 1]))
                i, j = i - 1, j - 1
                continue
        if i > 0 and d[i][j] == d[i - 1][j] + 1:
            path.append(("del", ref[i - 1], None))
            i -= 1
            continue
        path.append(("ins", None, hyp[j - 1]))
        j -= 1
    path.reverse()
    return path


def _norm(s: str) -> str:
    """Collapse runs of whitespace to one space and trim the ends. Case is kept."""
    return " ".join(s.split())


def cer(ref: str, hyp: str):
    """Character error rate, spaces included. None when the reference is empty."""
    ref, hyp = _norm(ref), _norm(hyp)
    if not ref:
        return None
    return levenshtein(ref, hyp) / len(ref)


def wer(ref: str, hyp: str):
    """Word error rate over whitespace split words. None when there are no reference words."""
    r, h = ref.split(), hyp.split()
    if not r:
        return None
    return levenshtein(r, h) / len(r)


def edit_counts(ref, hyp) -> dict:
    """Count of each operation on the path from align(): keys sub, ins, del, ok."""
    counts = {"sub": 0, "ins": 0, "del": 0, "ok": 0}
    for op, _, _ in align(ref, hyp):
        counts[op] += 1
    return counts
