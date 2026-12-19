"""Stop words: utterances that mean "do not go on", recognised without asking the model."""

from __future__ import annotations

import re

from deskpilot.listen.text import canonical

_STOP = re.compile(
    r"(?:hey \w+ )?"  # wake word
    r"(?:(?:no|wait) )?"
    r"(?:please )?"
    r"(?:stop(?: stop)?|wait|cancel|never ?mind|hold on|hold it(?: there)?|hold off(?: on sending)?"
    r"|scratch that|stop what youre doing|stop controlling the browser"
    r"|(?:stop|cancel) (?:that|this|it|this task|that request|the last command|typing))"
    r"(?: (?:please|now|immediately))?"
)


def is_stop(text: str) -> bool:
    """True only if the whole utterance is a stop phrase: "stop the music" is a task."""
    return _STOP.fullmatch(canonical(text)) is not None
