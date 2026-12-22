import asyncio

import numpy as np

from deskpilot.observe import windows as W
from deskpilot.observe.capture import CaptureError, Frame
from deskpilot.observe.desktop_watcher import DesktopWatcher
from deskpilot.state import Slot

MON = [{"activeWorkspace": {"id": 1}, "specialWorkspace": {"id": 0}}]


def client(sid, cls, title="t"):
    return {"stableId": sid, "address": "0x" + sid, "class": cls, "pid": 5, "workspace": {"id": 1},
            "monitor": 0, "at": [30, 40], "size": [64, 64], "floating": False, "fullscreen": 0,
            "hidden": False, "mapped": True, "visible": True, "focusHistoryID": 0,
            "title": title}  # fmt: skip


class Elements:
    async def list(self):
        return ()


class FakeCapture:
    def __init__(self):
        self.shade, self.fail, self.grabs = 0, 0, []

    async def grab(self, wid):
        self.grabs.append(wid)
        if self.fail:
            self.fail -= 1
            raise CaptureError("not yet")
        px = np.full((64, 64, 4), self.shade, np.uint8)
        px.flags.writeable = False
        return Frame(len(self.grabs), 1, 2, px, 0)


def test_snapshots_follow_the_active_allowed_window():
    answers = {"clients": [client("a", "org.gnome.Calculator", "/home/x/n")], "monitors": MON,
               "activewindow": {"stableId": "a"}}  # fmt: skip

    async def query(cmd):
        return answers[cmd]

    async def run():
        tracker = W.WindowTracker(W.Policy(), query)
        await tracker.refresh()
        cap = FakeCapture()
        cap.fail = 2
        watcher = DesktopWatcher(tracker, cap, Elements(), idle_hz=100, active_hz=100)
        out = Slot()
        task = asyncio.create_task(watcher.run(out))
        await asyncio.sleep(0.4)
        if task.done():
            task.result()
        first = out.get()
        assert first.sendable and first.window_id == "a" and first.app == "calculator"
        assert (first.frame.x, first.frame.y) == (30, 40) and first.settled
        cap.shade = 200  # the picture changes
        await asyncio.sleep(0.2)
        assert out.get().seq > first.seq and out.get().window_id == "a"
        answers["activewindow"] = {"stableId": "zz"}  # focus goes to something else
        await tracker.refresh()
        await asyncio.sleep(0.2)
        closed = out.get()
        assert not closed.sendable and closed.window_id == "" and closed.elements == ()
        n = len(cap.grabs)
        await asyncio.sleep(0.2)
        assert len(cap.grabs) == n  # nothing is captured while the active window is not allowed
        task.cancel()
        if task.done() and not task.cancelled():
            task.result()

    asyncio.run(run())


def _setup(elements):
    answers = {"clients": [client("a", "org.gnome.Calculator"), client("b", "org.gnome.Nautilus")],
               "monitors": MON, "activewindow": {"stableId": "a"}}  # fmt: skip

    async def query(cmd):
        return answers[cmd]

    tracker = W.WindowTracker(W.Policy(), query)
    return answers, tracker, DesktopWatcher(tracker, FakeCapture(), elements, idle_hz=100, active_hz=100)


def test_focus_moving_during_the_element_list_discards_the_snapshot():
    class Slow:
        async def list(self):
            answers["activewindow"] = {"stableId": "b"}  # the focus moves while the tree is read
            await tracker.refresh()
            return ()

    answers, tracker, watcher = _setup(Slow())

    async def run():
        await tracker.refresh()
        out = Slot()
        task = asyncio.create_task(watcher.run(out))
        await asyncio.sleep(0.3)
        task.cancel()
        # whatever was put out is for the window that now has the focus, never "a" with b's list
        got = out.get()
        assert got is None or got.window_id == "b"

    asyncio.run(run())


def test_password_focus_makes_the_snapshot_unsendable_and_its_picture_black():
    from deskpilot.state import Element, Rect

    class Pw(Elements):
        async def focused(self):
            return Element("e1", "fp", "atspi", "password", "Password", Rect(0, 0, 1, 1), True, True, "w")

    answers, tracker, watcher = _setup(Pw())

    async def run():
        await tracker.refresh()
        out = Slot()
        task = asyncio.create_task(watcher.run(out))
        await asyncio.sleep(0.3)
        task.cancel()
        got = out.get()
        assert got is not None and not got.sendable and got.window == ""

    asyncio.run(run())


def test_unknown_focus_does_not_block():
    class Unknown(Elements):
        async def focused(self):
            return None

    answers, tracker, watcher = _setup(Unknown())

    async def run():
        await tracker.refresh()
        out = Slot()
        task = asyncio.create_task(watcher.run(out))
        await asyncio.sleep(0.3)
        task.cancel()
        assert out.get().sendable

    asyncio.run(run())
