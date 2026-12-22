from types import SimpleNamespace as NS

import numpy as np

from bench.desktop.baseline import desktop_capture
from deskpilot.observe.capture import Frame
from deskpilot.observe.windows import Desktop, Window


def win(app="calculator", allowed=True, x=100, y=50):
    return Window("1a2b", "0x1", app, 5, 9, 0, x, y, 400, 300, False, False, True, True, 0, allowed)


class Tracker:
    def __init__(self, *states):
        self.states, self.reads = list(states), 0

    async def refresh(self):
        self.reads += 1
        active = self.states[min(self.reads, len(self.states)) - 1]
        return Desktop(self.reads, (active,) if active else (), active, frozenset({9}))


class Grabber:
    def __init__(self):
        self.ids = []

    async def grab(self, window_id):
        self.ids.append(window_id)
        return Frame(len(self.ids), 7, 8, np.zeros((300, 400, 4), np.uint8))


class Elements:
    def __init__(self):
        self.calls = 0

    async def list(self):
        self.calls += 1
        return (NS(id="e1"),)


async def test_a_snapshot_is_the_active_window_grabbed_by_id_with_its_elements():
    grab, listed = Grabber(), Elements()
    capture = desktop_capture(Tracker(win()), grab, listed, encode=lambda raw: b"jpeg")
    snap = await capture()
    assert (snap.sendable, snap.app, snap.window_id, snap.window) == (True, "calculator", "1a2b", "")
    assert (snap.frame.x, snap.frame.y, snap.frame.width, snap.frame.height) == (100, 50, 400, 300)
    assert snap.frame.jpeg() == b"jpeg" and snap.elements[0].id == "e1"
    assert snap.t_capture_ns == 7 and grab.ids == ["1a2b"]


async def test_nothing_is_grabbed_or_listed_when_the_active_window_is_not_allowed():
    grab, listed = Grabber(), Elements()
    for active in (win("other", allowed=False), None):
        snap = await desktop_capture(Tracker(active), grab, listed)()
        assert not snap.sendable and snap.elements == () and snap.app == "other" and snap.window == ""
    assert grab.ids == [] and listed.calls == 0


async def test_every_call_reads_the_compositor_and_the_window_again():
    tracker, grab = Tracker(win(x=0), win(x=300)), Grabber()
    capture = desktop_capture(tracker, grab, Elements())
    first, second = await capture(), await capture()
    assert (first.frame.x, second.frame.x) == (0, 300) and second.seq == first.seq + 1
    assert tracker.reads == 2 and len(grab.ids) == 2
