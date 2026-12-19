"""Compare transcripts: the spellings a recogniser may choose freely count as the same words."""

from __future__ import annotations

import re

from deskpilot.listen.numbers import digits

SPELLINGS = {
    "ok": "okay",
    "maximise": "maximize",
    "minimise": "minimize",
    "unmaximise": "unmaximize",
    "summarise": "summarize",
    "labelled": "labeled",
}


def canonical(text: str) -> str:
    """Lower case, no punctuation, British and American spellings and number words unified."""
    text = text.lower().replace("%", " percent ").replace("'", "").replace("’", "")
    words = re.sub(r"[\W_]+", " ", text).split()
    return " ".join(SPELLINGS.get(w, w) for w in digits(words))


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(edit distance in words, number of reference words), both after :func:`canonical`."""
    ref, hyp = canonical(reference).split(), canonical(hypothesis).split()
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        previous, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (r != h))
    return row[-1], len(ref)
