"""Versioned state shared by the loops: data types, the latest-value slot and the module interfaces.

All timestamps are `time.monotonic_ns()` and their field names end in `_ns`.
"""

from __future__ import annotations

import asyncio
import threading
import time
import unicodedata
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

now_ns = time.monotonic_ns

IMAGE_SIZE = (1280, 720)  # every JPEG sent to the model, and so the space of click_xy

Source = Literal["cdp", "atspi"]
IntentState = Literal["IDLE", "SPEAKING", "STABLE", "FINAL"]
Relation = Literal["new", "extends", "replaces", "cancels"]
Outcome = Literal["executed", "dropped", "held", "needs_confirm"]
LocateStatus = Literal["same", "moved", "gone", "covered", "disabled"]


def normalise(text: str) -> str:
    """Lower case, punctuation removed, whitespace collapsed.

    Intent `rev` is bumped only when this changes. Apostrophes vanish ("don't" -> "dont"), other
    punctuation separates words, and "." or ":" between two digits is kept so "3.5" differs from "35".
    """
    text = text.lower()
    out = []
    for i, ch in enumerate(text):
        if ch in "'’":
            continue
        if unicodedata.category(ch).startswith("P"):
            in_number = (
                ch in ".:" and 0 < i < len(text) - 1 and text[i - 1].isdigit() and text[i + 1].isdigit()
            )
            out.append(ch if in_number else " ")
        else:
            out.append(ch)
    return " ".join("".join(out).split())


@dataclass(frozen=True)
class Rect:
    """Physical screen pixels, origin at the top-left of the output."""

    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class Element:
    id: str  # "e17"; the same fingerprint keeps the same id for the whole session
    fp: str  # source + role + name + ancestor path (+ DOM backend node id)
    source: Source
    role: str
    name: str
    rect: Rect
    enabled: bool
    editable: bool
    window: str


class FrameRef:
    """A raw frame that is JPEG-encoded only when first needed, and at most once.

    `x`, `y` is where the frame's top-left is on the screen. `encode` turns `raw` into JPEG bytes of
    `IMAGE_SIZE`. `jpeg()` blocks, so call it from a thread.
    """

    def __init__(
        self, width: int, height: int, raw: Any, encode: Callable[[Any], bytes], x: int = 0, y: int = 0
    ) -> None:
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.raw = raw
        self._encode = encode
        self._jpeg: bytes | None = None
        self._lock = threading.Lock()

    @property
    def encoded(self) -> bool:
        return self._jpeg is not None

    def jpeg(self) -> bytes:
        with self._lock:
            if self._jpeg is None:
                self._jpeg = self._encode(self.raw)
            return self._jpeg

    def to_image(self, rect: Rect) -> Rect:
        """A screen rectangle in the pixels of the encoded picture."""
        sx, sy = IMAGE_SIZE[0] / self.width, IMAGE_SIZE[1] / self.height
        x, y = round((rect.x - self.x) * sx), round((rect.y - self.y) * sy)
        return Rect(x, y, round(rect.w * sx), round(rect.h * sy))

    def to_screen(self, x: int, y: int) -> tuple[int, int]:
        """A point of the encoded picture on the screen."""
        return self.x + round(x * self.width / IMAGE_SIZE[0]), self.y + round(y * self.height / IMAGE_SIZE[1])


@dataclass(frozen=True)
class Snapshot:
    seq: int  # +1 for every frame that passes the change gate
    t_capture_ns: int
    frame: FrameRef
    elements: tuple[Element, ...]
    window: str
    app: str
    settled: bool
    sendable: bool = False  # False: nothing of this snapshot may leave the machine
    window_id: str = ""  # compositor id of the captured window; "" when unknown


@dataclass(frozen=True)
class Intent:
    rev: int  # +1 whenever the normalised text or the state's goal changes
    goal: int  # +1 on "replaces"/"cancels", and on new speech after FINAL
    text: str
    state: IntentState
    relation: Relation
    t_onset_ns: int
    t_last_speech_ns: int
    ready: bool = False  # still speaking, but the text so far is worth asking about


@dataclass(frozen=True)
class Command:
    id: int
    gen: int
    seq: int
    rev: int
    goal: int
    verb: str
    args: tuple
    target: str | None
    t_emitted_ns: int
    deadline_ns: int
    confirmed: bool = False  # the user said yes to this one irreversible command


@dataclass(frozen=True)
class Receipt:
    command_id: int
    outcome: Outcome
    reason: str
    t_ns: int


@dataclass(frozen=True)
class Located:
    status: LocateStatus
    rect: Rect | None


@dataclass(frozen=True)
class Request:
    """One model call. Sent in this order: `system`, `image`, `context`, `instruction`."""

    system: str  # static rules
    instruction: str
    context: str = ""  # element list and executed commands
    image: bytes | None = None  # JPEG
    max_tokens: int = 200
    purpose: str = "live"  # recorded in the call ledger
    scene: str = ""  # scene and step select the recorded answer on replay
    step: int = 0


class Slot[T]:
    """Holds only the newest value. Use from the event loop thread only."""

    def __init__(self) -> None:
        self._value: T | None = None
        self._version = 0
        self._event = asyncio.Event()

    @property
    def version(self) -> int:
        """0 until the first `put`, then +1 per `put`."""
        return self._version

    def put(self, value: T) -> None:
        self._value = value
        self._version += 1
        self._event.set()
        self._event = asyncio.Event()

    def get(self) -> T | None:
        return self._value

    async def changed(self, since: int) -> int:
        """Wait until the version is newer than `since`, and return the current version."""
        while self._version <= since:
            await self._event.wait()
        return self._version


class ScreenSource(Protocol):
    async def run(self, out: Slot[Snapshot]) -> None: ...


class ElementProvider(Protocol):
    async def list(self) -> tuple[Element, ...]: ...

    async def locate(self, el: Element) -> Located:
        """A fresh lookup, never cached. An element whose role or name changed is "gone"."""
        ...

    async def focused(self) -> Element | None:
        """What has the keyboard right now. None means unknown."""
        ...

    async def reaches(self, x: int, y: int) -> bool:
        """Whether input at this screen point lands in the captured window.

        The capture shows the window even when something covers it, so its pixels cannot tell.
        """
        ...

    async def on_screen(self, x: int, y: int) -> tuple[int, int] | None:
        """Frame point -> screen point, with the window position read now. None if off screen or covered.

        A window can move without its content changing, so no snapshot's position is good enough to click.
        """
        ...


class SpeechSource(Protocol):
    """Speech recognition and typed instructions both implement this."""

    async def run(self, out: Slot[Intent]) -> None: ...


class ModelClient(Protocol):
    def stream(self, req: Request) -> AsyncIterator[str]: ...

    async def warm(self, req: Request) -> None: ...


class Executor(Protocol):
    async def submit(self, cmd: Command) -> Receipt: ...

    def cancel_before(self, gen: int) -> None: ...


class InputDevice(Protocol):
    async def move(self, x: int, y: int) -> None: ...

    async def click(self, button: str = "left") -> None: ...

    async def scroll(self, dx: int, dy: int) -> None: ...

    async def key(self, combo: str) -> None: ...

    async def text(self, text: str) -> None: ...
