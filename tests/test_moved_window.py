"""A window that moves between the model's look and the input: the real element lookup, patch match,
coordinate conversion and executor together, on a real page."""

import os
import time

import pytest

from bench import headless
from bench.scenes.server import SceneServer
from deskpilot.execute.executor import Executor
from deskpilot.execute.guards import SentFrames
from deskpilot.observe.gate import match_patch
from deskpilot.state import Command, Intent, Slot, now_ns

pytestmark = pytest.mark.skipif(not os.path.exists(headless.BROWSER), reason="no Chromium-based browser")

# The page's own button, moved down a little: the model's picture is stale by these pixels too.
_SHIFT_JS = "document.querySelector('[data-k=the-link]').style.cssText='position:relative;top:12px'"


async def _snapshot(watcher, stage, seq):
    frame = await stage.screen.capture.next_frame(0)
    return await watcher._snapshot(seq, frame, settled=True)


async def _setup(stage, scenes, run):
    await stage.open(scenes.task_url("link", run, 7))
    deadline = time.monotonic() + 10
    while not any(e["type"] == "ready" for e in scenes.events(run)):
        assert time.monotonic() < deadline
        await headless.asyncio.sleep(0.02)
    await headless.asyncio.sleep(0.3)


@pytest.mark.parametrize("verb", ["click", "click_xy"])
async def test_a_moved_window_is_still_hit(verb):
    scenes = SceneServer().start()
    try:
        async with headless.headless_stage() as stage:
            screen, window = stage.screen, stage.window
            window.x, window.y = 100, 50
            await _setup(stage, scenes, "moved1")
            watcher = screen.watcher()
            then = await _snapshot(watcher, stage, 1)
            link = next(e for e in then.elements if e.name == "Read the full report")
            assert (then.frame.x, then.frame.y) == (100, 50) and link.rect.x > 100

            intents, snapshots, frames = Slot(), Slot(), SentFrames()
            frames.add(then)
            now = now_ns()
            intents.put(Intent(1, 1, "click the link", "FINAL", "new", now, now))

            seen = screen.capture.latest.seq
            await stage.session.call("Runtime.evaluate", expression=_SHIFT_JS)
            await screen.capture.next_frame(seen)
            window.x, window.y = 340, 210
            snapshots.put(await _snapshot(watcher, stage, 2))

            executor = Executor(
                intents, snapshots, screen.elements, screen.device, screen.takeover, frames,
                match_patch=match_patch, pointer=screen.pointer,
            )  # fmt: skip
            if verb == "click":
                args, target = (), link.id
            else:  # as the scheduler passes it: screen pixels of the window the model saw
                centre = (link.rect.x + link.rect.w // 2, link.rect.y + link.rect.h // 2)
                args, target = centre, None
            command = Command(1, 1, 1, 1, 1, verb, args, target, now, now_ns() + 5_000_000_000)
            receipt = await executor.submit(command)
            assert receipt.outcome == "executed", receipt.reason

            await headless.asyncio.sleep(0.3)
            clicks = [e["k"] for e in scenes.events("moved1") if e["type"] == "click"]
            assert clicks == ["the-link"]
            # where the pointer went: the window's place now, plus the link's own shift
            cx, cy = link.rect.x + link.rect.w // 2, link.rect.y + link.rect.h // 2
            assert abs(screen.device.at[0] - (cx + 240)) <= 2
            assert abs(screen.device.at[1] - (cy + 160 + 12)) <= 2
    finally:
        scenes.stop()
