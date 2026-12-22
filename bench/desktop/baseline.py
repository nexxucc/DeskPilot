"""The snapshot source of the sequential baselines on the whole desktop.

B0, B1 and B1-fast run the loop of `bench.baseline` unchanged. What differs from the browser runs is
only where a picture comes from: the active allowed window, grabbed by its compositor id, with the
elements of whichever provider serves that window. Same privacy rule as the agent: an active window that
is not allowed gives a snapshot that is not sendable, with no elements and no title.
"""

import time
from collections.abc import Awaitable, Callable

from deskpilot.observe.gate import encode_jpeg
from deskpilot.state import FrameRef, Snapshot


def desktop_capture(tracker, windows, elements, encode: Callable = encode_jpeg) -> Callable[[], Awaitable]:
    """`await capture()` is a fresh `Snapshot` of the active window, read just now.

    `tracker` has `refresh()` returning the compositor's `Desktop`; `windows` has `grab(window_id)`;
    `elements` is an ElementProvider. Nothing is cached: a baseline asks again for every call.
    """
    seq = 0

    async def capture() -> Snapshot:
        nonlocal seq
        seq += 1
        desktop = await tracker.refresh()
        win = desktop.active_allowed
        if win is None:
            # nothing may leave: an empty picture and no names, so a request cannot be built from it
            ref = FrameRef(1, 1, None, lambda raw: b"", 0, 0)
            return Snapshot(seq, time.monotonic_ns(), ref, (), "", "other", True, False, "")
        frame = await windows.grab(win.window_id)
        listed = await elements.list()
        ref = FrameRef(frame.width, frame.height, frame.pixels, encode, win.x, win.y)
        return Snapshot(seq, frame.t_capture_ns, ref, listed, "", win.app, True, True, win.window_id)

    return capture
