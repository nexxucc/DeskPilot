import asyncio
import threading
import time

import numpy as np

from deskpilot.observe.capture import Frame, ScreenCapture


def frame(seq: int) -> Frame:
    return Frame(seq, 0, 0, np.zeros((2, 3, 4), np.uint8))


async def test_next_frame_waits_for_a_newer_frame_and_skips_old_ones():
    cap = ScreenCapture()
    cap.latest = frame(1)
    assert (await cap.next_frame()).seq == 1

    waiter = asyncio.create_task(cap.next_frame(after_seq=1))
    await asyncio.sleep(0)
    assert not waiter.done()
    cap.latest = frame(5)
    cap._new.set()
    newest = await waiter
    assert (newest.seq, newest.width, newest.height) == (5, 3, 2)


class FakeSink:
    """Like appsink with max-buffers=1: a pull returns the newest frame not yet taken."""

    def __init__(self):
        self.newest = None

    def emit(self, _signal, _timeout):
        sample, self.newest = self.newest, None
        time.sleep(0 if sample else 0.005)
        return sample


def test_idle_rate_skips_frames_but_keeps_the_last_one():
    cap, sink, taken = ScreenCapture(idle_fps=10), FakeSink(), []
    cap._on_sample = taken.append
    thread = threading.Thread(target=cap._pull, args=(sink,))
    thread.start()
    try:
        for number in range(1, 31):
            sink.newest = number
            time.sleep(0.01)
        time.sleep(0.25)
    finally:
        cap._stop.set()
        cap._wake.set()
        thread.join(1)
    assert taken[-1] == 30 and len(taken) <= 6
