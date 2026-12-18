"""Nothing is sendable until the captured window has shown the pattern the demo page was told to draw."""

import asyncio
import io

import numpy as np
import pytest
from PIL import Image

from deskpilot.observe.capture import Frame
from deskpilot.observe.gate import ChangeGate, ScreenWatcher
from deskpilot.observe.privacy import WindowProof
from deskpilot.state import Rect, Slot

W, H, BAR = 900, 700, 80


class Window:
    """The demo page and the capture of some window."""

    def __init__(self, captures_the_page=True):
        self.captures_the_page = captures_the_page
        self.cells = None
        self.latest = None
        self.stream = 1
        self.size = (W, H)
        self.seq = 0
        self.new = asyncio.Event()
        self.draw()

    def draw(self):
        width, height = self.size
        pixels = np.full((height, width, 4), 255, np.uint8)
        pixels[:BAR, :, :3] = 128
        if self.cells and self.captures_the_page:
            for i, rgb in enumerate(self.cells):
                top, left = BAR + i // 4 * (height - BAR) // 4, i % 4 * width // 4
                pixels[top : top + (height - BAR) // 4, left : left + width // 4, :3] = rgb[::-1]
        self.seq += 1
        self.latest = Frame(self.seq, self.seq * 1000, 0, pixels, self.stream)
        self.new.set()

    async def next_frame(self, after):
        while self.latest.seq <= after:
            self.new.clear()
            await self.new.wait()
        return self.latest

    async def show_pattern(self, colours, grid):
        self.cells = [tuple(int(v) for v in c[4:-1].split(",")) for c in colours]
        self.draw()
        return self.size[0], self.size[1] - BAR

    async def clear_pattern(self):
        if self.cells:
            self.cells = None
            self.draw()

    async def drive(self):
        """The compositor: keep sending frames, so that a waiter is not left hanging."""
        while True:
            await asyncio.sleep(0.01)
            self.draw()


@pytest.fixture
async def running():
    tasks = []

    def start(window):
        tasks.append(asyncio.create_task(window.drive()))
        return window

    yield start
    for task in tasks:
        task.cancel()


async def test_the_right_window_is_proven(running):
    window = running(Window())
    proof = WindowProof(window, window)
    assert not proof.allows(window.latest)
    before = window.latest
    assert await proof.prove()
    assert proof.allows(window.latest) and not proof.allows(before) and window.cells is None


async def test_another_window_is_never_proven(running):
    window = running(Window(captures_the_page=False))
    proof = WindowProof(window, window, timeout_s=0.2)
    assert not await proof.prove()
    assert not proof.allows(window.latest) and window.cells is None


@pytest.mark.parametrize("change", ["resized", "restarted"])
async def test_proof_ends_with_the_size_or_the_stream(running, change):
    window = running(Window())
    proof = WindowProof(window, window)
    await proof.prove()
    if change == "resized":
        window.size = (W + 100, H)
    else:
        window.stream += 1
    window.draw()
    assert proof.stale and not proof.allows(window.latest)
    assert await proof.prove() and proof.allows(window.latest)


async def snapshot_of(window, proof):
    class Elements:
        async def list(self):
            return ()

    async def place():
        return Rect(70, 20, W, H), "test page", "brave"

    out = Slot()
    task = asyncio.create_task(ScreenWatcher(window, Elements(), ChangeGate(), proof, place).run(out))
    try:
        await asyncio.wait_for(out.changed(0), 2)
    finally:
        task.cancel()
    snapshot = out.get()
    return snapshot, np.asarray(Image.open(io.BytesIO(snapshot.frame.jpeg())).convert("RGB"))


async def test_unproven_snapshots_are_black_and_nameless():
    window = Window()
    snapshot, rgb = await snapshot_of(window, WindowProof(window, window))
    assert not snapshot.sendable and rgb.max() == 0 and (snapshot.window, snapshot.app) == ("", "")


async def test_proven_snapshots_carry_the_picture_and_its_position(running):
    window = running(Window())
    proof = WindowProof(window, window)
    await proof.prove()
    snapshot, rgb = await snapshot_of(window, proof)
    assert snapshot.sendable and rgb.max() > 200
    assert (snapshot.frame.x, snapshot.frame.y, snapshot.window) == (70, 20, "test page")
