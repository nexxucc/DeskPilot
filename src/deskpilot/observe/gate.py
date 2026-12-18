"""The change gate: which frames matter, when the screen has settled, and pixel-patch matching."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image

from deskpilot.observe.capture import Frame, ScreenCapture
from deskpilot.observe.privacy import WindowProof
from deskpilot.state import Element, ElementProvider, FrameRef, Rect, Slot, Snapshot

SCALE = 4  # comparisons use every 4th pixel of the green channel
IMAGE_SIZE = (1280, 720)
JPEG_QUALITY = 80
RECHECK_S = 0.1


@dataclass(frozen=True)
class GateConfig:
    tile: int = 10  # in scaled pixels, so 40x40 on screen
    pixel_delta: int = 16  # a sample has changed if it differs by more than this
    tile_samples: int = 6  # changed samples that make a tile count; a text caret stays below
    settle_ms: int = 150
    elements_every_ms: int = 100  # at most this often while the screen keeps changing


class ChangeGate:
    def __init__(self, config: GateConfig | None = None, ignore: Sequence[Rect] = ()) -> None:
        self.config = config or GateConfig()
        self.ignore = tuple(ignore)  # physical pixels: panel, clock
        self._reference: np.ndarray | None = None

    def changed(self, pixels: np.ndarray) -> bool:
        """Compare with the last frame that passed, so that slow drift adds up."""
        small = pixels[::SCALE, ::SCALE, 1].astype(np.int16)
        if self._reference is None or self._reference.shape != small.shape:
            self._reference = small
            return True
        moved = np.abs(small - self._reference) > self.config.pixel_delta
        for r in self.ignore:
            moved[r.y // SCALE : -(-(r.y + r.h) // SCALE), r.x // SCALE : -(-(r.x + r.w) // SCALE)] = False
        t = self.config.tile
        padded = np.pad(moved, ((0, -moved.shape[0] % t), (0, -moved.shape[1] % t)))
        counts = padded.reshape(padded.shape[0] // t, t, padded.shape[1] // t, t).sum(axis=(1, 3))
        if not (counts >= self.config.tile_samples).any():
            return False
        self._reference = small
        return True


def encode_jpeg(pixels: np.ndarray) -> bytes:
    height, width = pixels.shape[:2]
    image = Image.frombuffer("RGB", (width, height), pixels, "raw", "BGRX", 0, 1)
    out = io.BytesIO()
    image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR).save(out, "JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


class ScreenWatcher:
    """The `ScreenSource`: one snapshot per changed frame, and the same one again once settled.

    Without a `proof` no snapshot is sendable and every encoded picture is black.
    """

    def __init__(
        self,
        capture: ScreenCapture,
        elements: ElementProvider,
        gate: ChangeGate | None = None,
        proof: WindowProof | None = None,
        window: Callable[[], Awaitable[tuple[Rect, str, str] | None]] | None = None,
    ) -> None:
        self.capture = capture
        self.elements = elements
        self.gate = gate or ChangeGate()
        self.proof = proof
        self.window = window  # where the captured window is on screen, with title and app
        self._placed = (Rect(0, 0, 0, 0), "", "")
        self._listed: tuple[Element, ...] = ()
        self._listed_at = float("-inf")

    async def _list(self, force: bool) -> tuple[Element, ...]:
        now = asyncio.get_running_loop().time()
        if force or now - self._listed_at >= self.gate.config.elements_every_ms / 1000:
            try:
                self._listed = await self.elements.list()
            except Exception:  # no browser, mid-navigation: there are just no elements
                self._listed = ()
            self._listed_at = now
        return self._listed

    async def _place(self) -> tuple[Rect, str, str]:
        if self.window is not None:
            try:
                found = await self.window()
            except Exception:  # no browser, mid-navigation
                found = None
            if found is not None:  # off screen: keep the last place, input is refused elsewhere
                self._placed = found
        return self._placed

    async def _snapshot(self, seq: int, frame: Frame, settled: bool) -> Snapshot:
        elements = await self._list(force=settled)
        place, title, app = await self._place()
        sendable = self.proof is not None and self.proof.allows(frame)
        if not sendable:
            title = app = ""
        ref = FrameRef(
            frame.width,
            frame.height,
            frame.pixels,
            # the raw frame stays whole for local patch matching; an unproven one is never encoded
            encode_jpeg if sendable else lambda p: encode_jpeg(np.zeros_like(p)),
            x=place.x,
            y=place.y,
        )
        return Snapshot(seq, frame.t_capture_ns, ref, elements, title, app, settled, sendable)

    async def run(self, out: Slot[Snapshot]) -> None:
        loop = asyncio.get_running_loop()
        seen = seq = 0
        newest: Frame | None = None
        last: Snapshot | None = None
        settle_at: float | None = None
        while True:
            wake = [settle_at] if settle_at is not None else []
            if last is not None and not last.sendable and self.proof is not None:
                if self.proof.stale:
                    self.proof.prove_again()
                wake.append(loop.time() + RECHECK_S)  # the proof may have come through
            try:
                async with asyncio.timeout_at(min(wake, default=None)):
                    newest = await self.capture.next_frame(seen)
            except TimeoutError:
                settling = settle_at is not None and loop.time() >= settle_at
                snapshot = await self._snapshot(seq, newest, settled=settling or last.settled)
                if settling:
                    settle_at = None
                if settling or snapshot.sendable:
                    last = snapshot
                    out.put(last)
                continue
            seen = newest.seq
            if not self.gate.changed(newest.pixels):
                continue
            seq += 1
            settle_at = loop.time() + self.gate.config.settle_ms / 1000
            last = await self._snapshot(seq, newest, settled=False)
            out.put(last)


def _find_patch(
    then: np.ndarray, now: np.ndarray, x: int, y: int, size: int, search: int, tolerance: float
) -> tuple[int, int] | None:
    height, width = then.shape[:2]
    if now.shape != then.shape or not (0 <= x < width and 0 <= y < height):
        return None
    left = min(max(x - size // 2, 0), width - size)
    top = min(max(y - size // 2, 0), height - size)
    patch = then[top : top + size, left : left + size, 1].astype(np.int16)
    offsets = sorted(
        ((dx, dy) for dy in range(-search, search + 1) for dx in range(-search, search + 1)),
        key=lambda o: o[0] ** 2 + o[1] ** 2,
    )
    x0, y0 = max(left - search, 0), max(top - search, 0)
    area = now[y0 : top + search + size, x0 : left + search + size, 1].astype(np.int16)
    # nothing moved, the usual case
    if np.abs(area[top - y0 : top - y0 + size, left - x0 : left - x0 + size] - patch).mean() <= tolerance:
        return x, y
    # a sparse comparison narrows the offsets down, then the full patch decides
    windows = np.lib.stride_tricks.sliding_window_view(area, (size, size))
    rough = np.abs(windows[:, :, ::4, ::4] - patch[::4, ::4]).mean(axis=(2, 3))
    best: tuple[float, int, int] | None = None
    for dx, dy in offsets:
        row, column = top + dy - y0, left + dx - x0
        if not (0 <= row < rough.shape[0] and 0 <= column < rough.shape[1]):
            continue
        if rough[row, column] > tolerance * 3:
            continue
        error = float(np.abs(windows[row, column] - patch).mean())
        if error <= tolerance and (best is None or error < best[0]):
            best = (error, x + dx, y + dy)
    return None if best is None else (best[1], best[2])


async def match_patch(
    then: FrameRef, now: FrameRef, x: int, y: int, size: int = 64, search: int = 24, tolerance: float = 6.0
) -> tuple[int, int] | None:
    """Where the patch around (x, y) of `then` is in `now`, or None. All points are frame-relative."""
    return await asyncio.to_thread(_find_patch, then.raw, now.raw, x, y, size, search, tolerance)
