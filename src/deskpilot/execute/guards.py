"""The checks a command passes before any input is sent, and what they need from outside.

Order: superseded, late, user takeover, risk, target. The first four are in `check` and never await,
so they can be repeated right before the input. The target check is the executor's last await.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol

from deskpilot.execute.risk import Level
from deskpilot.state import Command, FrameRef, Intent, Outcome, Snapshot

MS = 1_000_000
TARGET_REASONS = frozenset({"gone", "covered", "disabled", "patch_mismatch"})


@dataclass(frozen=True)
class Config:
    takeover_window_ms: int = 1_000
    confirm_ttl_ms: int = 15_000  # longer than the scheduler's window, to cover the spoken answer
    patch_size: int = 64
    patch_search: int = 24
    text_chunk: int = 20  # characters typed between checks, so that "stop" ends a long text


class Takeover(Protocol):
    def last_input_ns(self) -> int | None:
        """When the user last used the pointer or keyboard. Input made by this program does not count."""
        ...


class PatchMatcher(Protocol):
    async def __call__(
        self, then: FrameRef, now: FrameRef, x: int, y: int, size: int, search: int
    ) -> tuple[int, int] | None:
        """Where the patch around (x, y) of `then` is in `now`, or None. All points are frame-relative."""
        ...


class Pointer(Protocol):
    async def position(self) -> tuple[int, int] | None:
        """Where the pointer is, in screen pixels. None means unknown."""
        ...


class Opener(Protocol):
    async def open_app(self, name: str) -> None:
        """Raises for an app that is not on the allow list."""
        ...

    async def goto(self, url: str) -> None: ...


class SentFrames:
    """The last few snapshots the model was shown, by `seq`: commands refer to these."""

    def __init__(self, keep: int = 3) -> None:
        self._keep = keep
        self._snapshots: OrderedDict[int, Snapshot] = OrderedDict()

    def add(self, snapshot: Snapshot) -> None:
        self._snapshots[snapshot.seq] = snapshot
        self._snapshots.move_to_end(snapshot.seq)
        while len(self._snapshots) > self._keep:
            self._snapshots.popitem(last=False)

    def get(self, seq: int) -> Snapshot | None:
        return self._snapshots.get(seq)


def superseded(cmd: Command, floor_gen: int, intent: Intent | None) -> bool:
    return cmd.gen < floor_gen or intent is None or cmd.goal != intent.goal


def check(
    cmd: Command,
    *,
    floor_gen: int,
    intent: Intent | None,
    now_ns: int,
    last_input_ns: int | None,
    level: Level,
    config: Config,
) -> tuple[Outcome, str] | None:
    """Guards 1 to 4. None means the command may go on to the target check."""
    if superseded(cmd, floor_gen, intent):
        return "dropped", "superseded"
    if now_ns > cmd.deadline_ns:
        return "dropped", "late"
    if last_input_ns is not None and now_ns - last_input_ns < config.takeover_window_ms * MS:
        return "dropped", "user_override"
    if level == "reversible":
        return None
    # IDLE with the same rev only follows FINAL
    if intent.state == "SPEAKING" or intent.rev != cmd.rev:
        return "held", "intent not stable"
    if level == "irreversible" and not cmd.confirmed:
        return "needs_confirm", "irreversible"
    return None
