"""The only writer to the input device. Commands run one at a time, in the order they were submitted."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol

from deskpilot.execute.guards import (
    MS,
    TARGET_REASONS,
    Config,
    Opener,
    PatchMatcher,
    Pointer,
    SentFrames,
    Takeover,
    check,
    superseded,
)
from deskpilot.execute.risk import Level, classify, typing_level
from deskpilot.state import (
    Command,
    Element,
    ElementProvider,
    InputDevice,
    Intent,
    Outcome,
    Receipt,
    Rect,
    Slot,
    Snapshot,
    now_ns,
)

_SCROLL = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


class WindowGuard(Protocol):
    async def reason(self, window_id: str, x: int, y: int) -> str | None: ...

    async def active_reason(self, window_id: str) -> str | None: ...


class _Drop(Exception):
    pass


@dataclass(frozen=True)
class _Unconfirmed:
    id: int
    verb: str
    args: tuple
    target: str | None
    expires_ns: int


def _centre(rect: Rect) -> tuple[int, int]:
    return rect.x + rect.w // 2, rect.y + rect.h // 2


def _element_at(elements: tuple[Element, ...], x: int, y: int) -> Element | None:
    hits = [
        el
        for el in elements
        if el.rect.x <= x < el.rect.x + el.rect.w and el.rect.y <= y < el.rect.y + el.rect.h
    ]
    return min(hits, key=lambda el: el.rect.w * el.rect.h, default=None)


class Executor:
    def __init__(
        self,
        intents: Slot[Intent],
        snapshots: Slot[Snapshot],
        elements: ElementProvider,
        device: InputDevice,
        takeover: Takeover,
        frames: SentFrames,
        match_patch: PatchMatcher | None = None,
        opener: Opener | None = None,
        emit: Callable[..., None] = lambda ev, t_ns=None, **extra: None,
        config: Config | None = None,
        clock: Callable[[], int] = now_ns,
        pointer: Pointer | None = None,
        windows: WindowGuard | None = None,
    ) -> None:
        self.intents = intents
        self.snapshots = snapshots
        self.elements = elements
        self._why = ""  # what the last target lookup said, for the trace
        self.device = device
        self.takeover = takeover
        self.frames = frames
        self.match_patch = match_patch
        self.opener = opener
        self.pointer = pointer
        self.windows = windows
        self.emit = emit
        self.config = config or Config()
        self.clock = clock
        self._lock = asyncio.Lock()
        self._floor_gen = 0
        self._dead_gen: int | None = None  # a target was lost: nothing else from that call
        self._unconfirmed: _Unconfirmed | None = None

    def cancel_before(self, gen: int) -> None:
        self._floor_gen = max(self._floor_gen, gen)

    async def submit(self, cmd: Command) -> Receipt:
        async with self._lock:
            return await self._submit(cmd)

    async def _submit(self, cmd: Command) -> Receipt:
        if cmd.gen == self._dead_gen:
            return self._reject(cmd, "dropped", "superseded")
        if cmd.confirmed and not self._take_confirmation(cmd):
            return self._reject(cmd, "dropped", "not_confirmed")

        self._why = ""
        element = self._element(cmd)
        focused = await self._keyboard_focus() if cmd.verb == "key" else None
        verdict = self._check(cmd, element, self._asked_point(cmd), focused)
        if verdict:
            return self._reject(cmd, *verdict)

        t_start = self.clock()
        try:
            point, aimed = await self._locate(cmd, element)
            await self._window_check(cmd, point)
        except _Drop as drop:
            return self._reject(cmd, "dropped", str(drop), t_start)
        except Exception as error:  # a broken lookup must not stop the program
            return self._reject(cmd, "dropped", f"locate_failed: {type(error).__name__}", t_start)

        # the world moved on while locating; from here to the first input nothing awaits
        verdict = self._check(cmd, element, aimed, focused)
        if verdict:
            return self._reject(cmd, *verdict, t_start)

        xy = {"x": point[0], "y": point[1]} if point else {}
        self.emit("action", **self._ids(cmd), verb=cmd.verb, **xy)
        typed: list[str] = []
        try:
            verdict = await self._act(cmd, point, typed)
        except _Drop as drop:
            verdict = "dropped", str(drop)
        except Exception as error:
            verdict = "dropped", f"input_failed: {type(error).__name__}"
        if verdict:
            sent = sum(map(len, typed))
            receipt = self._reject(cmd, *verdict)
            # the caller has to know that part of the text is on the screen
            return replace(receipt, reason=f"{receipt.reason} typed={sent}") if sent else receipt
        return Receipt(cmd.id, "executed", "", self.clock())

    # --- guards ---

    def _on_screen(self) -> tuple[Element, ...]:
        snapshot = self.snapshots.get()
        return snapshot.elements if snapshot else ()

    def _element(self, cmd: Command) -> Element | None:
        if cmd.target is None:
            return None
        for snapshot in (self.frames.get(cmd.seq), self.snapshots.get()):
            for el in snapshot.elements if snapshot else ():
                if el.id == cmd.target:
                    return el
        return None

    def _asked_point(self, cmd: Command) -> tuple[int, int] | None:
        """The frame point a click_xy was aimed at, in the picture the model saw."""
        then = self.frames.get(cmd.seq)
        if cmd.verb != "click_xy" or then is None:
            return None
        return cmd.args[0] - then.frame.x, cmd.args[1] - then.frame.y

    async def _keyboard_focus(self) -> Element | None:
        try:
            return await self.elements.focused()
        except Exception:  # unknown is the careful answer
            return None

    def _check(
        self, cmd: Command, element: Element | None, aimed: tuple | None, focused: Element | None
    ) -> tuple[Outcome, str] | None:
        """`aimed` is the frame point of a click_xy."""
        on_screen = self._on_screen()
        snapshot = self.snapshots.get()
        if cmd.verb == "key" and not (snapshot and snapshot.sendable):
            return "dropped", "gone"  # keys go to the front window, which may be one that is not ours
        if aimed and snapshot:
            # element rects belong to the snapshot's window position, not to where the window is now
            element = _element_at(on_screen, aimed[0] + snapshot.frame.x, aimed[1] + snapshot.frame.y)
        return self._judge(cmd, classify(cmd.verb, cmd.args, element, focused, on_screen, self._app()))

    def _app(self) -> str:
        snapshot = self.snapshots.get()
        return snapshot.app.lower() if snapshot else "browser"

    def _judge(self, cmd: Command, level: Level) -> tuple[Outcome, str] | None:
        verdict = check(
            cmd,
            floor_gen=self._floor_gen,
            intent=self.intents.get(),
            now_ns=self.clock(),
            last_input_ns=self.takeover.last_input_ns(),
            level=level,
            config=self.config,
        )
        if verdict and verdict[0] == "needs_confirm":
            expires = self.clock() + self.config.confirm_ttl_ms * MS
            self._unconfirmed = _Unconfirmed(cmd.id, cmd.verb, cmd.args, cmd.target, expires)
        return verdict

    def _take_confirmation(self, cmd: Command) -> bool:
        """A confirmation is good for the one command that asked for it, once."""
        waiting, self._unconfirmed = self._unconfirmed, None
        return (
            waiting is not None
            and (waiting.id, waiting.verb, waiting.args, waiting.target)
            == (cmd.id, cmd.verb, cmd.args, cmd.target)
            and self.clock() <= waiting.expires_ns
        )

    async def _locate(
        self, cmd: Command, element: Element | None
    ) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
        """Where to act right now, and for click_xy the frame point that is. Raises _Drop if it is lost."""
        if cmd.target is not None:
            if element is None:
                self._why = "not_listed"
                raise _Drop("gone")
            found = await self.elements.locate(element)
            self._why = f"locate_{found.status}"
            if found.status not in ("same", "moved") or found.rect is None:
                raise _Drop(found.status if found.status in TARGET_REASONS else "gone")
            return _centre(found.rect), None
        if cmd.verb == "scroll":
            return await self._scroll_point(), None
        if cmd.verb != "click_xy":
            return None, None
        then, now = self.frames.get(cmd.seq), self.snapshots.get()
        aimed = self._asked_point(cmd)
        if then is None or now is None or aimed is None:
            raise _Drop("patch_mismatch")
        if now.seq != then.seq:
            if self.match_patch is None:
                raise _Drop("patch_mismatch")
            aimed = await self.match_patch(
                then.frame, now.frame, *aimed, self.config.patch_size, self.config.patch_search
            )
            if aimed is None:
                raise _Drop("patch_mismatch")
        return await self._place(aimed), aimed

    async def _window_check(self, cmd: Command, point: tuple[int, int] | None) -> None:
        """For every provider: the point must still be inside the window of the snapshot, by id, on a
        shown workspace and not covered; keys and text need that window to be the active one."""
        if self.windows is None or cmd.verb in ("open", "goto"):
            return
        then = self.frames.get(cmd.seq)
        window_id = then.window_id if then else ""
        if not window_id:
            return  # a snapshot without a window id (the browser path) is guarded by reaches()
        reason = (
            await self.windows.reason(window_id, *point)
            if point
            else await self.windows.active_reason(window_id)
        )
        if reason:
            raise _Drop(reason)

    async def _place(self, frame_point: tuple[int, int]) -> tuple[int, int]:
        """The screen point for input aimed by position, with no element lookup to say what is on top."""
        point = await self.elements.on_screen(*frame_point)
        if point is None:
            raise _Drop("covered")
        return point

    async def _scroll_point(self) -> tuple[int, int] | None:
        """The wheel goes to whatever is under the pointer: bring it into the active window first."""
        snapshot = self.snapshots.get()
        if snapshot is None:
            return None
        frame = snapshot.frame
        try:
            at = await self.pointer.position() if self.pointer else None
        except Exception:  # unknown: move it
            at = None
        # reaches() is true only inside the window where it is now
        if at and await self.elements.reaches(*at):
            return None
        return await self._place((frame.width // 2, frame.height // 2))

    def _reject(self, cmd: Command, outcome: Outcome, reason: str, t_locate: int | None = None) -> Receipt:
        if reason in TARGET_REASONS:
            self._dead_gen = cmd.gen
        now = self.clock()
        locate_ms = None if t_locate is None else round((now - t_locate) / MS, 1)
        extra = self._why_target(cmd) if reason in TARGET_REASONS and cmd.target is not None else {}
        self.emit("guard", **self._ids(cmd), outcome=outcome, reason=reason, locate_ms=locate_ms, **extra)
        return Receipt(cmd.id, outcome, reason, now)

    def _why_target(self, cmd: Command) -> dict:
        """What a target drop was checked against: ids and counts only, never titles."""
        then, now = self.frames.get(cmd.seq), self.snapshots.get()
        ids_then = [el.id for el in then.elements] if then else []
        ids_now = [el.id for el in now.elements] if now else []
        return {
            "verb": cmd.verb,
            "target": cmd.target,
            "why": self._why,
            "listed_then": len(ids_then),
            "listed_now": len(ids_now),
            "in_then": cmd.target in ids_then,
            "in_now": cmd.target in ids_now,
            "seq_now": now.seq if now else None,
            "ids_then": ids_then[:40],
        }

    @staticmethod
    def _ids(cmd: Command) -> dict:
        return {"seq": cmd.seq, "rev": cmd.rev, "goal": cmd.goal, "gen": cmd.gen, "cmd": cmd.id}

    # --- input ---

    def _still_wanted(self, cmd: Command) -> None:
        """Between the input events of one command."""
        if superseded(cmd, self._floor_gen, self.intents.get()):
            raise _Drop("superseded")

    async def _act(
        self, cmd: Command, point: tuple[int, int] | None, typed: list[str]
    ) -> tuple[Outcome, str] | None:
        """Send the input. Text that got through is added to `typed`."""
        verb = cmd.verb
        if verb in ("open", "goto"):
            if self.opener is None:
                raise _Drop("unsupported")
            await (self.opener.open_app if verb == "open" else self.opener.goto)(cmd.args[0])
            return
        if verb == "key":
            await self.device.key(cmd.args[0])
            return
        if point:
            await self.device.move(*point)
            if verb == "hover":
                return
            self._still_wanted(cmd)
        if verb == "scroll":
            direction, notches = cmd.args
            dx, dy = _SCROLL[direction]
            await self.device.scroll(dx * notches, dy * notches)
        elif verb in ("click", "click_xy"):
            await self.device.click()
        elif verb == "rclick":
            await self.device.click("right")
        elif verb == "dblclick":
            await self.device.click()
            self._still_wanted(cmd)
            await self.device.click()
        elif verb == "type":
            await self.device.click()
            return await self._type(cmd, typed)
        else:
            raise _Drop("unsupported")

    async def _type(self, cmd: Command, typed: list[str]) -> tuple[Outcome, str] | None:
        """After the click: ask where the keys go now, then send the text a piece at a time."""
        text = cmd.args[0]
        focused = await self._keyboard_focus()
        self._still_wanted(cmd)
        verdict = self._judge(cmd, typing_level(text, focused, self._on_screen(), self._app()))
        if verdict:
            return verdict
        for start in range(0, len(text), self.config.text_chunk):
            if start:
                await asyncio.sleep(0)  # lets a "stop" arrive even if the device never yields
                self._still_wanted(cmd)
                if self.intents.get().rev != cmd.rev:
                    raise _Drop("superseded")
                last = self.takeover.last_input_ns()
                if last is not None and self.clock() - last < self.config.takeover_window_ms * MS:
                    raise _Drop("user_override")
            chunk = text[start : start + self.config.text_chunk]
            await self.device.text(chunk)
            typed.append(chunk)
        return None
