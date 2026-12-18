"""Whether a frame may leave the machine. Default deny.

The capture is one window, so nothing else on the desktop is ever in a frame. The user chooses that
window in the share prompt, though, and could choose the wrong one. So the demo page shows a random
colour pattern, and nothing is sendable until the capture has shown exactly that pattern. The proof
holds for one stream at one size.
"""

from __future__ import annotations

import asyncio
import secrets
from typing import Protocol

import numpy as np

from deskpilot.observe.capture import Frame

GRID = 4  # GRID x GRID cells over the page
COLOURS = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255), (0, 0, 0))
TOLERANCE = 60  # per channel; colour management shifts pure colours a little


class PatternPage(Protocol):
    async def show_pattern(self, colours: list[str], grid: int) -> tuple[float, float]:
        """Cover the page with the cells. Returns the page size in physical pixels."""
        ...

    async def clear_pattern(self) -> None: ...


def shows_pattern(pixels: np.ndarray, page: tuple[float, float], cells: list[tuple[int, int, int]]) -> bool:
    """`page` sits at the bottom of the window, centred, under the browser's own bars."""
    height, width = pixels.shape[:2]
    page_width, page_height = page
    left, top = (width - page_width) / 2, height - page_height
    if left < -1 or top < -1:
        return False
    for i, rgb in enumerate(cells):
        x = int(left + (i % GRID + 0.5) * page_width / GRID)
        y = int(top + (i // GRID + 0.5) * page_height / GRID)
        if not (0 <= x < width and 0 <= y < height):
            return False
        seen = pixels[y, x, 2::-1].astype(int)  # BGRx -> RGB
        if np.abs(seen - rgb).max() > TOLERANCE:
            return False
    return True


class WindowProof:
    def __init__(self, capture, page: PatternPage, timeout_s: float = 3.0) -> None:
        self.capture = capture
        self.page = page
        self.timeout_s = timeout_s
        self._proven: tuple[int, int, int] | None = None  # stream, width, height
        self._since_ns = 0
        self._task: asyncio.Task | None = None

    def _matches(self, frame: Frame) -> bool:
        """Same stream and size as proven, and the stream has not restarted or broken since."""
        return (
            self._proven == (frame.stream, frame.width, frame.height) and self.capture.stream == frame.stream
        )

    def allows(self, frame: Frame) -> bool:
        return self._matches(frame) and frame.t_capture_ns >= self._since_ns

    @property
    def stale(self) -> bool:
        """It was proven once, and the window has changed size or stream since."""
        frame = self.capture.latest
        return self._proven is not None and frame is not None and not self._matches(frame)

    def prove_again(self) -> None:
        """In the background, one attempt at a time."""
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self.prove())

    async def _frame_where(self, after: int, page, cells, present: bool) -> Frame:
        while True:
            frame = await self.capture.next_frame(after)
            after = frame.seq
            if shows_pattern(frame.pixels, page, cells) is present:
                return frame

    async def prove(self) -> bool:
        cells = [secrets.choice(COLOURS) for _ in range(GRID * GRID)]
        self._since_ns = float("inf")  # nothing is allowed while the pattern is up
        try:
            async with asyncio.timeout(self.timeout_s):
                before = self.capture.latest.seq if self.capture.latest else 0
                page = await self.page.show_pattern([f"rgb{c}" for c in cells], GRID)
                shown = await self._frame_where(before, page, cells, present=True)
                await self.page.clear_pattern()
                clean = await self._frame_where(shown.seq, page, cells, present=False)
        except Exception:  # timeout, no page, no capture: not proven
            return False
        finally:
            try:
                await self.page.clear_pattern()
            except Exception:  # the page is gone, and the pattern with it
                pass
        if (clean.stream, clean.width, clean.height) != (shown.stream, shown.width, shown.height):
            return False
        self._proven = (clean.stream, clean.width, clean.height)
        self._since_ns = clean.t_capture_ns
        return True
