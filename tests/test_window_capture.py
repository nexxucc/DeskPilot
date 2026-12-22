import asyncio

import pytest

from deskpilot.observe.capture import CaptureError
from deskpilot.observe.window_capture import WindowCapture, parse_ppm
from deskpilot.observe.windows import Policy, WindowTracker


def ppm(w, h, rgb=(10, 20, 30), comment=b""):
    return b"P6\n" + comment + f"{w} {h}\n255\n".encode() + bytes(rgb) * (w * h)


def test_parse_ppm_to_bgrx():
    px = parse_ppm(ppm(3, 2))
    assert px.shape == (2, 3, 4) and tuple(px[1, 2]) == (30, 20, 10, 255) and not px.flags.writeable


def test_parse_ppm_comment_and_errors():
    assert parse_ppm(ppm(2, 2, comment=b"# x\n")).shape == (2, 2, 4)
    with pytest.raises(CaptureError):
        parse_ppm(b"P5\n1 1\n255\n\x00")
    with pytest.raises(CaptureError):
        parse_ppm(ppm(4, 4)[:-5])


def test_bad_window_id_is_refused_before_any_process_starts():
    with pytest.raises(CaptureError):
        asyncio.run(WindowCapture(_tracker([])).grab("1; rm"))


def _tracker(clients):
    async def query(cmd):
        return {"clients": clients, "monitors": [], "activewindow": {}}[cmd]

    return WindowTracker(Policy(), query)


def test_unknown_or_not_allowed_window_is_refused_before_grim_starts(monkeypatch):
    other = {"stableId": "ab", "class": "someapp", "pid": 5, "workspace": {"id": 1}}
    allowed = {"stableId": "cd", "class": "org.gnome.Calculator", "pid": 6, "workspace": {"id": 1}}
    started = []

    async def fake_exec(*a, **k):
        started.append(a)
        raise OSError

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    async def run():
        t = _tracker([other, allowed])
        await t.refresh()
        cap = WindowCapture(t)
        for wid in ("ab", "ff"):
            with pytest.raises(CaptureError, match="allow list"):
                await cap.grab(wid)
        assert started == []
        with pytest.raises(OSError):  # an allowed one gets as far as starting grim
            await cap.grab("cd")

    asyncio.run(run())
