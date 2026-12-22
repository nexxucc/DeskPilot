"""The model's answer: one command per line, parsed as soon as its newline arrives.

A last line without a newline is never turned into a command. An unparseable line is reported, not guessed at.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from deskpilot.state import IMAGE_SIZE

CONTROL = frozenset({"wait", "none", "done", "look"})
DIRECTIONS = ("up", "down", "left", "right")
DEFAULT_NOTCHES = 3

_ELEMENT = r"(?:[ea]\d+|<[ea]\d+>)"  # the model may keep one pair of angle brackets
_QUOTED = r'"((?:[^"\\]|\\["\\])*)"'
_PATTERNS = {
    "click": re.compile(rf"(?P<target>{_ELEMENT})"),
    "dblclick": re.compile(rf"(?P<target>{_ELEMENT})"),
    "rclick": re.compile(rf"(?P<target>{_ELEMENT})"),
    "hover": re.compile(rf"(?P<target>{_ELEMENT})"),
    "type": re.compile(rf"(?P<target>{_ELEMENT}) {_QUOTED}"),
    "key": re.compile(r"([A-Za-z0-9_]+(?:\+[A-Za-z0-9_]+)*)"),
    "scroll": re.compile(rf"(up|down|left|right)(?: (?P<target>{_ELEMENT}))?(?: (\d{{1,2}}))?"),
    "open": re.compile(_QUOTED),
    "goto": re.compile(_QUOTED),
    "click_xy": re.compile(r"(\d{1,4}) (\d{1,4})"),
}


@dataclass(frozen=True)
class Parsed:
    verb: str
    args: tuple
    target: str | None
    line: str


@dataclass(frozen=True)
class Unparsed:
    line: str


def parse_line(line: str) -> Parsed | Unparsed:
    line = line.strip()
    verb, _, rest = line.partition(" ")
    if verb in CONTROL:
        return Unparsed(line) if rest else Parsed(verb, (), None, line)
    pattern = _PATTERNS.get(verb)
    match = pattern.fullmatch(rest) if pattern else None
    if not match:
        return Unparsed(line)
    target = match.groupdict().get("target")
    if target and target.startswith("<"):
        line = line.replace(target, target[1:-1], 1)
        target = target[1:-1]
    args: tuple = ()
    if verb == "type":
        args = (_unescape(match[2]),)
    elif verb == "key":
        args = (match[1],)
    elif verb == "scroll":
        args = (match[1], int(match[3] or DEFAULT_NOTCHES))
    elif verb in ("open", "goto"):
        args = (_unescape(match[1]),)
        if not args[0] or (verb == "goto" and not args[0].startswith(("http://", "https://"))):
            return Unparsed(line)
    elif verb == "click_xy":
        args = (int(match[1]), int(match[2]))
        if not (args[0] < IMAGE_SIZE[0] and args[1] < IMAGE_SIZE[1]):
            return Unparsed(line)
    return Parsed(verb, args, target, line)


def _unescape(text: str) -> str:
    return re.sub(r'\\(["\\])', r"\1", text)


class LineParser:
    """One per model call. Anything still buffered when the call ends is discarded with it."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, chunk: str) -> list[Parsed | Unparsed]:
        self._buffer += chunk
        *lines, self._buffer = self._buffer.split("\n")
        return [parse_line(line) for line in lines if line.strip()]

    @property
    def partial(self) -> str:
        return self._buffer
