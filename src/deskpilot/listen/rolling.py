"""Which stretch of audio to decode while someone is still speaking, so a stop word acts at once."""

from __future__ import annotations

from deskpilot.listen.audio import RATE

ROLL_EVERY = RATE // 4  # how often
ROLL_FOR = RATE * 5 // 2  # for how long after speech starts: longer than any stop phrase
ROLL_LEAD = RATE // 2  # audio kept from before the detector noticed speech


class Rolling:
    """Sample positions in, the span to decode (or None) out."""

    def __init__(self) -> None:
        self.onset = self.done = None

    def span(self, speaking: bool, at: int) -> tuple[int, int] | None:
        if not speaking:
            self.onset = None
            return None
        if self.onset is None:
            self.onset = self.done = at
        if at - self.done < ROLL_EVERY or at - self.onset > ROLL_FOR:
            return None
        self.done = at
        return max(0, self.onset - ROLL_LEAD), at
