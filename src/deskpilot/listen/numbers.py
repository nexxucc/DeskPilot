"""Number words to digits, for comparing "desktop one" with "desktop 1"."""

from __future__ import annotations

UNITS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
VALUES = {w: i for i, w in enumerate(UNITS)} | {w: 10 * i for i, w in enumerate(TENS, 2)}


def digits(words: list[str]) -> list[str]:
    out: list[str] = []
    value: int | None = None
    for word in words:
        n = VALUES.get(word)
        if word == "hundred" and value is not None:
            value *= 100
        elif n is None:
            if value is not None:
                out.append(str(value))
                value = None
            out.append(word)
        elif value is None:
            value = n
        elif value % 100 == 0 and value or (value % 100 >= 20 and value % 10 == 0 and n < 10):
            value += n
        else:
            out.append(str(value))
            value = n
    if value is not None:
        out.append(str(value))
    return out
