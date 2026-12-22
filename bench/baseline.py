"""The sequential loops the agent is compared against: wait, look, ask, act, repeat.

B0 is the traditional loop, B1 the same loop well tuned, B1-fast is B1 with the agent's own end-of-speech
wait (replayed runs only), so a gain cannot be put down to a shorter silence alone. Screen capture, model,
prompt builder, parser and input device are passed in, so both use exactly the code the agent uses.

Shared by B0 and B1: the same capture and JPEG encoding, prompt builder, parser, model and token limit; a
fresh capture for every call; the whole response is read before the first command runs; element positions
come from that capture and are not looked up again; no staleness, takeover or risk checks, so these loops
are only ever run against the test pages. B0 and B1 take the text once the speech source marks it final, so
their end-of-speech wait is the later of that and `silence_ms`; B1-fast also takes a stable text.

The loop keeps listening while it works. Utterances are handled in order; one that arrives while a goal is
running is taken up before the next step. A stop word ends the goal without a model call, as in the agent.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any

MS = 1_000_000
# Positive dy scrolls down, positive dx scrolls right, in wheel notches.
_SCROLL = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


@dataclass(frozen=True)
class Settings:
    name: str
    silence_ms: int  # silence after the last speech before the loop starts
    new_connection_per_call: bool
    image_every_call: bool  # otherwise the agent's own image policy decides
    settle_ms: int = 400  # pause after acting, before looking again
    wait_ms: int = 2_000  # pause after a `wait` answer
    max_calls: int = 15
    max_s: float = 60.0
    max_tokens: int = 200
    sendable_wait_ms: int = 2_000  # for a screen that may be sent, before the first call of a goal
    sendable_wait_running_ms: int = 10_000  # the same once the goal has made a call
    sendable_poll_ms: int = 50
    end_states: tuple[str, ...] = ("FINAL", "IDLE")  # speech states whose text may be taken
    replay_only: bool = False


B0 = Settings("B0", silence_ms=800, new_connection_per_call=True, image_every_call=True)
B1 = Settings("B1", silence_ms=500, new_connection_per_call=False, image_every_call=False)
B1_FAST = replace(
    B1, name="B1-fast", silence_ms=200, end_states=("STABLE", "FINAL", "IDLE"), replay_only=True
)
SYSTEMS = (B0, B1, B1_FAST)


@dataclass
class Parts:
    speech: Any  # Slot[Intent]
    capture: Callable[[], Awaitable[Any]]  # a fresh Snapshot
    model: Any  # warm ModelClient, kept between calls
    new_model: Callable[[], Any]  # a ModelClient with no open connection
    build_request: Callable[..., Any]
    wants_image: Callable[..., bool]
    parse_line: Callable[[str], Any]
    input: Any  # InputDevice
    emit: Callable[..., None]  # Tracer.emit
    open_app: Callable[[str], Awaitable[None]] | None = None
    goto: Callable[[str], Awaitable[None]] | None = None


async def endpoint(speech, settings: Settings, after_rev: int = 0):
    """The next instruction newer than `after_rev`, once the user has been silent for `silence_ms`."""
    while True:
        version = speech.version
        intent = speech.get()
        timeout = None
        if intent and intent.text and intent.rev > after_rev and intent.state in settings.end_states:
            left_ns = intent.t_last_speech_ns + settings.silence_ms * MS - time.monotonic_ns()
            if left_ns <= 0:
                return intent
            timeout = left_ns / 1e9
        try:
            await asyncio.wait_for(speech.changed(version), timeout)
        except TimeoutError:
            pass


async def _listen(speech, settings: Settings, pending: asyncio.Queue) -> None:
    rev = 0
    while True:
        intent = await endpoint(speech, settings, rev)
        rev = intent.rev
        pending.put_nowait(intent)


def _describe(snapshot, item) -> str:
    """The history line, in the same form the agent uses."""
    for el in snapshot.elements:
        if el.id == item.target:
            return f'{item.line}  ({el.role} "{" ".join(el.name.split())[:40]}")'
    return item.line


async def _act(parts: Parts, snapshot, item, ids: dict) -> bool:
    """Run one command. False if it could not be run, which also drops the rest of the response."""
    verb, args, device = item.verb, item.args, parts.input
    point = None
    if item.target is not None:
        element = next((e for e in snapshot.elements if e.id == item.target), None)
        if element is None:
            parts.emit("guard", **ids, outcome="dropped", reason="unknown_target", line=item.line[:100])
            return False
        r = element.rect
        point = (r.x + r.w // 2, r.y + r.h // 2)
    elif verb == "click_xy":
        point = snapshot.frame.to_screen(args[0], args[1])
    elif verb == "scroll":
        frame = snapshot.frame
        point = (frame.x + frame.width // 2, frame.y + frame.height // 2)

    handler = {"open": parts.open_app, "goto": parts.goto}.get(verb)
    if verb in ("open", "goto") and handler is None:
        parts.emit("guard", **ids, outcome="dropped", reason="unsupported", line=item.line[:100])
        return False

    xy = {"x": point[0], "y": point[1]} if point else {}
    parts.emit("action", **ids, verb=verb, **xy)
    if handler:
        await handler(args[0])
        return True
    if point:
        await device.move(*point)
    if verb in ("click", "click_xy", "type"):
        await device.click("left")
    elif verb == "dblclick":
        await device.click("left")
        await device.click("left")
    elif verb == "rclick":
        await device.click("right")
    elif verb == "scroll":
        dx, dy = _SCROLL[args[0]]
        await device.scroll(dx * args[1], dy * args[1])
    elif verb == "key":
        await device.key(args[0])
    if verb == "type":
        await device.text(args[0])
    return True


class _Loop:
    def __init__(self, parts: Parts, settings: Settings, scene: str):
        self.parts, self.settings, self.scene = parts, settings, scene
        self.pending: asyncio.Queue = asyncio.Queue()
        self.model = parts.new_model() if settings.new_connection_per_call else parts.model
        self.gen = 0

    async def _sendable(self, intent, index: int):
        """A snapshot that may leave the machine, waiting as the agent does; None after `goal_failed`."""
        settings = self.settings
        wait_ms = settings.sendable_wait_running_ms if index else settings.sendable_wait_ms
        start = time.monotonic()
        while True:
            snapshot = await self.parts.capture()
            if snapshot.sendable:
                return snapshot
            if time.monotonic() - start >= wait_ms / 1000:
                self.parts.emit("goal_failed", goal=intent.goal, gen=self.gen, reason="screen is private")
                return None
            await asyncio.sleep(settings.sendable_poll_ms / 1000)

    async def goal(self, intent, history: list[str]) -> None:
        """Work on one instruction until it is finished, a limit is hit or another one is waiting."""
        parts, settings = self.parts, self.settings
        deadline = time.monotonic() + settings.max_s
        force_image = False
        trigger = "a"
        for index in range(settings.max_calls):
            if time.monotonic() > deadline or (index and not self.pending.empty()):
                return
            snapshot = await self._sendable(intent, index)
            if snapshot is None:
                return
            with_image = settings.image_every_call or parts.wants_image(
                call_index=index, elements=snapshot.elements, force=force_image
            )
            image, encode_wait_ms = None, None
            if with_image:
                encoding = time.monotonic_ns()
                image = await asyncio.to_thread(snapshot.frame.jpeg)
                encode_wait_ms = round((time.monotonic_ns() - encoding) / MS, 1)
            request = parts.build_request(
                snapshot,
                intent.text,
                history,
                image,
                scene=self.scene,
                step=index,
                max_tokens=settings.max_tokens,
            )
            self.gen += 1
            ids = {"gen": self.gen, "rev": intent.rev, "goal": intent.goal}
            text = await _ask(parts, self.model, request, ids, trigger, encode_wait_ms, snapshot.elements)
            if settings.new_connection_per_call:
                await self.model.aclose()
                # Built now, outside the timed path: only the connection itself should be new.
                self.model = parts.new_model()

            # The last piece has no newline, so it is not a command.
            items = [parts.parse_line(line) for line in text.split("\n")[:-1] if line.strip()]
            verbs = []
            for item in items:
                if not hasattr(item, "verb"):
                    parts.emit("guard", **ids, outcome="dropped", reason="unparseable", line=item.line[:100])
                    continue
                parts.emit("cmd_emitted", **ids, verb=item.verb)
                verbs.append(item)
            waiting = False
            for item in verbs:
                if item.verb in ("done", "none"):
                    return
                if item.verb == "wait":
                    waiting = True
                    break
                if not await _act(parts, snapshot, item, ids):
                    break
                history.append(_describe(snapshot, item))
            if not verbs:
                return
            force_image = waiting
            trigger = "d" if waiting else "b"
            await asyncio.sleep((settings.wait_ms if waiting else settings.settle_ms) / 1000)


async def run(parts: Parts, settings: Settings, *, scene: str = "") -> None:
    """Handle spoken instructions in order, tracing as the agent does. Runs until cancelled."""
    loop = _Loop(parts, settings, scene)
    listener = None
    try:
        if not settings.new_connection_per_call:
            await loop.model.connect()
        listener = asyncio.create_task(_listen(parts.speech, settings, loop.pending))
        goal, history = None, []
        while True:
            intent = await loop.pending.get()
            if intent.goal != goal:
                goal, history = intent.goal, []
            if intent.relation != "cancels":
                await loop.goal(intent, history)
    finally:
        if listener:
            listener.cancel()
        if settings.new_connection_per_call:
            await loop.model.aclose()


async def _ask(
    parts: Parts, model, request, ids: dict, trigger: str, encode_wait_ms: float | None, elements=()
) -> str:
    mode = "image" if request.image else "text"
    parts.emit(
        "call_start",
        **ids,
        trigger=trigger,
        mode=mode,
        image_bytes=len(request.image or b""),
        encode_wait_ms=encode_wait_ms,
        listed=[el.id for el in elements[:40]],
        listed_count=len(elements),
    )
    chunks: list[str] = []
    finish = "error"
    try:
        async for chunk in model.stream(request):
            if not chunks:
                parts.emit("first_token", **ids)
            chunks.append(chunk)
        finish = "ok"
    finally:
        stats = getattr(model, "last_stats", None)
        parts.emit("call_end", **ids, finish=finish, usage=stats.usage if stats else None)
    return "".join(chunks)
