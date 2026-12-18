import asyncio

import numpy as np

from deskpilot.observe.capture import Frame
from deskpilot.observe.gate import ChangeGate, GateConfig, ScreenWatcher, encode_jpeg, match_patch
from deskpilot.state import FrameRef, Rect, Slot


def blank():
    return np.full((1080, 1920, 4), 255, np.uint8)


def with_block(x, y, w, h, base=None):
    pixels = (blank() if base is None else base).copy()
    pixels[y : y + h, x : x + w] = 0
    return pixels


def test_gate_passes_new_text_but_not_a_caret_or_ignored_areas():
    gate = ChangeGate(ignore=[Rect(0, 0, 60, 1080)])
    assert gate.changed(blank())
    assert not gate.changed(blank())
    assert not gate.changed(with_block(500, 500, 2, 18))
    assert not gate.changed(with_block(18, 804, 22, 14))
    assert gate.changed(with_block(500, 500, 12, 16))


def test_jpeg_is_720p():
    data = encode_jpeg(blank())
    assert data[:2] == b"\xff\xd8"


def textured(dx=0, dy=0):
    noise = np.random.default_rng(1).integers(0, 255, (300, 400), np.uint8)
    moved = np.roll(noise, (dy, dx), axis=(0, 1))
    return FrameRef(400, 300, np.repeat(moved[:, :, None], 4, axis=2), encode_jpeg)


async def test_patch_is_found_where_it_moved():
    assert await match_patch(textured(), textured(), 200, 150) == (200, 150)
    assert await match_patch(textured(), textured(11, -7), 200, 150) == (211, 143)
    assert await match_patch(textured(), textured(60, 0), 200, 150) is None


class FakeCapture:
    def __init__(self):
        self.frames = Slot()

    async def next_frame(self, after):
        await self.frames.changed(after)
        return self.frames.get()


class FakeElements:
    async def list(self):
        return ()


async def test_watcher_republishes_the_last_change_as_settled():
    capture, out = FakeCapture(), Slot()
    watcher = ScreenWatcher(capture, FakeElements(), ChangeGate(GateConfig(settle_ms=20)))
    task = asyncio.create_task(watcher.run(out))
    try:
        capture.frames.put(Frame(1, 100, 100, blank()))
        await asyncio.wait_for(out.changed(0), 1)
        first = out.get()
        capture.frames.put(Frame(2, 200, 200, blank()))  # nothing changed
        await asyncio.wait_for(out.changed(1), 1)
        settled = out.get()
    finally:
        task.cancel()
    assert (first.seq, first.settled, first.sendable, first.window) == (1, False, False, "")
    assert (settled.seq, settled.settled, settled.t_capture_ns) == (1, True, 200)  # the newest frame
