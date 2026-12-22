"""Capture of one window by its compositor id, with no share prompt: `grim -T <id>`.

Nothing but that window is in the picture, also when it is on another workspace or covered.
The caller decides when to take one (on a change of the window, on speech, after an action);
a window that is not on the allow list is refused here as well.
"""

from __future__ import annotations

import asyncio
import re
import time

import numpy as np

from deskpilot.observe.capture import CaptureError, Frame
from deskpilot.observe.windows import WindowTracker

_ID = re.compile(r"[0-9a-f]{1,16}")


def parse_ppm(data: bytes) -> np.ndarray:
    """Binary P6 -> read-only (height, width, 4) BGRx."""
    if data[:2] != b"P6":
        raise CaptureError("not a P6 picture")
    fields: list[bytes] = []
    pos = 2
    while len(fields) < 3:
        while data[pos : pos + 1].isspace():
            pos += 1
        if data[pos : pos + 1] == b"#":
            pos = data.index(b"\n", pos)
            continue
        end = pos
        while not data[end : end + 1].isspace():
            end += 1
        fields.append(data[pos:end])
        pos = end
    width, height, maxval = (int(f) for f in fields)
    pos += 1  # one whitespace byte after the header
    if maxval != 255 or len(data) - pos < width * height * 3:
        raise CaptureError("short or unsupported picture")
    rgb = np.frombuffer(data, np.uint8, width * height * 3, pos).reshape(height, width, 3)
    out = np.empty((height, width, 4), np.uint8)
    out[..., 0], out[..., 1], out[..., 2], out[..., 3] = rgb[..., 2], rgb[..., 1], rgb[..., 0], 255
    out.flags.writeable = False
    return out


class WindowCapture:
    """`await grab(window_id)` returns a `Frame` of that window only."""

    def __init__(self, tracker: WindowTracker, timeout_s: float = 1.0) -> None:
        self.tracker = tracker
        self.timeout_s = timeout_s
        self._seq = 0
        self.stream = 0  # changes when the window's size changes

        self._size: dict[str, tuple[int, int]] = {}

    async def grab(self, window_id: str) -> Frame:
        if not _ID.fullmatch(window_id):
            raise CaptureError("bad window id")
        window = self.tracker.desktop.window(window_id)
        if window is None or not window.allowed:  # checked before any process starts
            raise CaptureError("window is not on the allow list")
        started = time.monotonic_ns()
        proc = await asyncio.create_subprocess_exec(
            "grim", "-T", window_id, "-t", "ppm", "-",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )  # fmt: skip
        try:
            data, err = await asyncio.wait_for(proc.communicate(), self.timeout_s)
        except TimeoutError:
            proc.kill()
            raise CaptureError("capture timed out") from None
        if proc.returncode != 0:
            raise CaptureError(f"window not capturable: {err.decode(errors='replace')[:80]}")
        pixels = await asyncio.to_thread(parse_ppm, data)
        size = (pixels.shape[1], pixels.shape[0])
        if self._size.get(window_id, size) != size:
            self.stream += 1
        self._size[window_id] = size
        self._seq += 1
        return Frame(self._seq, started, time.monotonic_ns(), pixels, self.stream)
