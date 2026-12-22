import asyncio
import dataclasses

import pytest

from deskpilot.state import FrameRef, Rect, Slot, normalise


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  Open   Chrome. ", "open chrome"),
        ("Open Chrome!", "open chrome"),
        ("No, don't.", "no dont"),
        ("sign-in", "sign in"),
        ("Set it to 3.5", "set it to 3.5"),
        ("at 10:30.", "at 10:30"),
        ("press ctrl+l", "press ctrl+l"),
    ],
)
def test_normalise(text, expected):
    assert normalise(text) == expected


def test_types_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Rect(0, 0, 1, 1).x = 2


def test_frame_encodes_once():
    calls = []
    frame = FrameRef(2, 1, b"raw", lambda raw: calls.append(raw) or b"jpg")
    assert calls == []
    assert frame.jpeg() == frame.jpeg() == b"jpg"
    assert calls == [b"raw"]


def test_slot_keeps_newest():
    slot = Slot()
    assert slot.get() is None and slot.version == 0
    slot.put(1)
    slot.put(2)
    assert slot.get() == 2 and slot.version == 2


async def test_slot_changed():
    slot = Slot()
    waiters = [asyncio.create_task(slot.changed(0)) for _ in range(2)]
    await asyncio.sleep(0)
    assert not any(w.done() for w in waiters)
    slot.put("a")
    assert await asyncio.gather(*waiters) == [1, 1]
    assert await slot.changed(0) == 1  # already newer: returns at once
    later = asyncio.create_task(slot.changed(1))
    await asyncio.sleep(0)
    assert not later.done()
    slot.put("b")
    assert await later == 2


def test_snapshot_window_id_defaults_to_empty():
    from deskpilot.state import FrameRef, Snapshot

    frame = FrameRef.__new__(FrameRef)
    snap = Snapshot(1, 0, frame, (), "w", "browser", True)
    assert snap.window_id == ""
    assert Snapshot(1, 0, frame, (), "w", "browser", True, window_id="0x1a").window_id == "0x1a"
