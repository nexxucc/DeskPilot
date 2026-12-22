import asyncio

import pytest

from deskpilot.execute.opener import DesktopOpener
from deskpilot.observe import windows as W

MON = [{"activeWorkspace": {"id": 1}, "specialWorkspace": {"id": 0}}]


def client(sid, cls, pid):
    return {"stableId": sid, "address": "0x" + sid, "class": cls, "pid": pid, "workspace": {"id": 1},
            "monitor": 0, "at": [0, 0], "size": [100, 100], "floating": False, "fullscreen": 0,
            "hidden": False, "mapped": True, "visible": True, "focusHistoryID": 0}  # fmt: skip


class Fake:
    def __init__(self):
        self.clients, self.active, self.spawned, self.focused, self.ready = [], "", [], [], []

    async def query(self, cmd):
        return {"clients": self.clients, "monitors": MON, "activewindow": {"stableId": self.active}}[cmd]

    def spawn(self, argv):
        self.spawned.append(tuple(argv))
        cls = {"kitty": "kitty", "gnome-calculator": "org.gnome.Calculator"}[argv[0]]
        self.clients.append(client("n1", cls, proc.pid))
        return proc

    async def focus(self, address):
        self.focused.append(address)
        self.active = address[2:]

    async def ready_fn(self, wid):
        self.ready.append(wid)


class Proc:
    pid = 4242

    def poll(self):
        return None

    def terminate(self):
        self.ended = True


proc = Proc()


def make(fake, **kw):
    tracker = W.WindowTracker(W.Policy(), fake.query)
    return DesktopOpener(tracker, None, spawn=fake.spawn, focus=fake.focus, ready=fake.ready_fn, **kw)


def test_unknown_app_refused_and_shortened_list_respected():
    fake = Fake()
    op = make(fake)
    with pytest.raises(ValueError):
        asyncio.run(op.open_app("firefox please"))
    op.tracker.policy.apps = ("calculator",)
    with pytest.raises(ValueError):
        asyncio.run(op.open_app("terminal"))
    assert fake.spawned == []


def test_starts_focuses_and_waits_until_capturable():
    fake = Fake()
    op = make(fake)
    asyncio.run(op.open_app("Calculator"))
    assert fake.spawned == [("gnome-calculator",)]
    assert fake.focused == ["0xn1"] and fake.ready == ["n1"]


def test_kitty_we_started_is_accepted_through_own_pids():
    fake = Fake()
    op = make(fake)
    asyncio.run(op.open_app("terminal"))
    assert op.tracker.desktop.window("n1").app == "kitty" and op.own_pids() == [4242]
    op.close()
    assert proc.ended


def test_existing_window_is_focused_not_started_again():
    fake = Fake()
    fake.clients = [client("c9", "org.gnome.Calculator", 7)]
    op = make(fake)
    asyncio.run(op.open_app("calc"))
    assert fake.spawned == [] and fake.focused == ["0xc9"]


def test_window_that_never_appears_times_out():
    fake = Fake()
    fake.spawn = lambda argv: proc
    op = make(fake, timeout_s=0.2)
    op._spawn = lambda argv: proc
    with pytest.raises(TimeoutError):
        asyncio.run(op.open_app("calculator"))


def test_an_ended_process_is_no_longer_trusted():
    fake = Fake()
    op = make(fake)
    asyncio.run(op.open_app("terminal"))
    assert op.own_pids() == [4242]
    proc.poll = lambda: 0  # ended: its pid may be reused by something else
    try:
        assert op.own_pids() == []
        assert op.tracker.policy.classify("kitty", 4242, lambda p: 1) == "other"
    finally:
        del proc.poll
