"""Put a misheard application name right, using the names of the installed applications."""

from __future__ import annotations

import difflib
import re

from deskpilot.listen.text import canonical

# The app name is whatever follows one of these.
_TRIGGER = re.compile(
    r"\b(?:open|launch|start|run|close|quit|exit|kill|focus|fire up|bring up|switch to|go to)"
    r"(?: up)?(?: the| my)? "
)
_MIN_SIMILARITY = 0.75

# The applications the agent may control, as they are spoken. Always offered, so a name is
# put right even when the machine's own list of applications does not have it.
ALLOWED_APPS = ("Calculator", "Files", "Calc", "Writer", "LibreOffice", "Terminal", "Kitty", "Browser")


def with_allowed(apps: list[str] | tuple[str, ...]) -> list[str]:
    """``apps`` plus the allowed applications, without repeats."""
    seen = {a.lower() for a in apps}
    return [*apps, *(a for a in ALLOWED_APPS if a.lower() not in seen)]


def _letters(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def _sound(letters: str) -> str:
    """A rough key for how a name sounds: similar consonants merged, later vowels dropped."""
    s = letters.replace("ph", "f").replace("ck", "k")
    s = s.translate(str.maketrans("cqzdbv", "kkstpf"))
    s = s[:1] + re.sub(r"[aeiouyhw]", "", s[1:])
    return re.sub(r"(.)\1+", r"\1", s)


def fix_app_name(text: str, apps: list[str]) -> str:
    """``text`` in canonical form, with the words after "open" etc. replaced by the closest app."""
    spoken = canonical(text)
    found = _TRIGGER.search(spoken)
    if not found:
        return spoken
    head, tail = spoken[: found.end()], spoken[found.end() :]
    heard = _letters(tail)
    if not heard or len(tail.split()) > 4:
        return spoken

    def score(app: str) -> float:
        name = _letters(app)
        ratio = difflib.SequenceMatcher(None, heard, name).ratio()
        same_sound = len(heard) >= 4 and _sound(heard) == _sound(name)
        return max(ratio, 0.9 if same_sound else 0.0)

    best = max(with_allowed(apps), key=score, default=None)
    if best is None or score(best) < _MIN_SIMILARITY:
        return spoken
    return head + canonical(best)
