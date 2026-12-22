"""The `ScreenSource` of version 2: one snapshot per change of the active allowed window.

The picture comes from `grim -T <window id>` at `idle_hz` without a goal and `active_hz` while one
runs. Same change gate and settled logic as the browser watcher. When the active window is not
allowed there is a snapshot with `sendable=False`, no elements and no picture.
"""

from __future__ import annotations

import asyncio

import numpy as np

from deskpilot.observe.capture import CaptureError, Frame
from deskpilot.observe.gate import ChangeGate, GateConfig, encode_jpeg
from deskpilot.observe.window_capture import WindowCapture
from deskpilot.observe.windows import Window, WindowTracker
from deskpilot.state import Element, ElementProvider, FrameRef, Slot, Snapshot

PASSWORD_ROLES = frozenset({"password", "password text", "password-text"})
_BLANK = np.zeros((1, 1, 4), np.uint8)


class DesktopWatcher:
    def __init__(
        self,
        tracker: WindowTracker,
        capture: WindowCapture,
        elements: ElementProvider,
        gate: ChangeGate | None = None,
        idle_hz: float = 5.0,
        active_hz: float = 15.0,
    ) -> None:
        self.tracker = tracker
        self.capture = capture
        self.elements = elements  # the router: it picks the provider for the active window
        self.gate = gate or ChangeGate(GateConfig())
        self.idle_hz, self.active_hz = idle_hz, active_hz
        self._active = False
        self._wake = asyncio.Event()
        tracker.listeners.append(lambda _: self._wake.set())  # a focus change is seen at once

    def set_active(self, active: bool) -> None:
        """Faster grabs while a goal runs or the user speaks."""
        self._active = active
        self._wake.set()

    async def _elements(self) -> tuple[Element, ...]:
        try:
            return tuple(await self.elements.list())
        except Exception:  # no tree, app busy: nothing to offer
            return ()

    def _still_active(self, window: Window) -> bool:
        now = self.tracker.desktop.active_allowed
        return now is not None and now.window_id == window.window_id

    async def _password_focused(self) -> bool:
        """A password field with the focus: no picture may leave. Unknown focus does not block."""
        try:
            focused = await self.elements.focused()
        except Exception:
            return False
        return focused is not None and focused.role in PASSWORD_ROLES

    async def _build(self, seq: int, frame: Frame, window: Window, settled: bool) -> Snapshot | None:
        """None if the focus moved while the list was read: the picture and the list would not match."""
        elements = await self._elements()
        hidden = await self._password_focused()
        if not self._still_active(window):
            return None
        encode = (lambda p: encode_jpeg(np.zeros_like(p))) if hidden else encode_jpeg
        ref = FrameRef(frame.width, frame.height, frame.pixels, encode, x=window.x, y=window.y)
        title = "" if hidden else window.title
        return Snapshot(
            seq, frame.t_capture_ns, ref, elements, title, window.app, settled, not hidden, window.window_id
        )

    @staticmethod
    def _closed(seq: int) -> Snapshot:
        """The active window may not be seen: nothing leaves the machine."""
        ref = FrameRef(1, 1, _BLANK, lambda _: b"")
        return Snapshot(seq, 0, ref, (), "", "other", True, False, "")

    async def run(self, out: Slot[Snapshot]) -> None:
        loop = asyncio.get_running_loop()
        seq, window_id = 0, None
        settle_at: float | None = None
        while True:
            desktop = self.tracker.desktop
            window = desktop.active_allowed
            if window is None:
                if window_id != "":
                    seq += 1
                    window_id, settle_at = "", None
                    out.put(self._closed(seq))
                await self._pause(1 / self.idle_hz)
                continue
            changed_window = window.window_id != window_id
            if changed_window:
                window_id = window.window_id
                self.gate = ChangeGate(self.gate.config, self.gate.ignore)
            try:
                frame = await self.capture.grab(window.window_id)
            except CaptureError:  # not yet drawn, or gone: try again shortly
                await self._pause(0.05)
                continue
            if not self._still_active(window):
                continue  # the focus moved while grim ran: that picture is not of the active window
            if self.gate.changed(frame.pixels) or changed_window:
                seq += 1
                settle_at = loop.time() + self.gate.config.settle_ms / 1000
                if snapshot := await self._build(seq, frame, window, False):
                    out.put(snapshot)
            elif settle_at is not None and loop.time() >= settle_at:
                settle_at = None
                if snapshot := await self._build(seq, frame, window, True):
                    out.put(snapshot)
            await self._pause(1 / (self.active_hz if self._active else self.idle_hz))

    async def _pause(self, seconds: float) -> None:
        self._wake.clear()
        try:
            await asyncio.wait_for(self._wake.wait(), seconds)
        except TimeoutError:
            pass
