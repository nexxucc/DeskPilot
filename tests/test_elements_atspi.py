from deskpilot.observe import elements_atspi as ea
from deskpilot.observe.elements import kind_of
from deskpilot.state import Rect


def raw(role: str, name: str, rect: tuple[int, int, int, int]) -> ea._Raw:
    return ea._Raw(None, role, name, rect, True, False, "")


def test_clean_replaces_home_and_collapses_doubled_names():
    assert ea.clean(f"{ea.HOME}/Documents") == "~/Documents"
    assert ea.clean("Home Home") == "Home"
    assert ea.clean("  Save   as ") == "Save as"
    assert ea.clean("Ab Ab Ab") == "Ab Ab Ab"


def test_intersect_clips_to_the_visible_part():
    assert ea.intersect((0, 0, 100, 100), (50, 60, 100, 100)) == (50, 60, 50, 40)
    assert ea.intersect((0, 0, 10, 10), (20, 20, 5, 5))[2:] == (0, 0)


def test_dedupe_keeps_one_target_per_place_preferring_the_wrapper():
    inner = raw("push button", "Main Menu", (10, 10, 30, 30))
    toggle = raw("toggle button", "Main Menu", (10, 10, 30, 30))
    other = raw("push button", "Save", (100, 10, 30, 30))
    kept = ea.dedupe([inner, toggle, other])
    assert [k.name for k in kept] == ["Main Menu", "Save"]
    assert kept[0].role in ea.WRAPPERS


def _client(address, pid, ws, at, size, **extra):
    return {
        "address": address, "pid": pid, "title": "t", "class": "c",
        "workspace": {"name": str(ws)}, "monitor": 0, "at": at, "size": size, **extra,
    }  # fmt: skip


MONITORS = [{"id": 0, "scale": 1, "activeWorkspace": {"name": "1"}}]


def test_place_finds_the_window_on_the_shown_workspace():
    clients = [_client("a", 5, 1, [10, 20], [300, 200]), _client("b", 6, 2, [0, 0], [50, 50])]
    p = ea.place(clients, MONITORS, {"address": "a"}, 5, None)
    assert p.window == Rect(10, 20, 300, 200) and p.focused and not p.blocked
    assert ea.place(clients, MONITORS, {"address": "a"}, 6, None) is None  # hidden workspace


def test_place_reports_floating_windows_above_and_fullscreen_blocks():
    clients = [
        _client("a", 5, 1, [0, 0], [300, 200]),
        _client("f", 7, 1, [100, 100], [50, 50], floating=True),
    ]
    p = ea.place(clients, MONITORS, {"address": "a"}, 5, None)
    assert p.above == (Rect(100, 100, 50, 50),)
    clients[1].update(floating=False, fullscreen=2)
    assert ea.place(clients, MONITORS, {"address": "a"}, 5, None).blocked


def test_place_matches_the_title_so_another_window_of_the_same_process_is_not_taken():
    clients = [_client("a", 5, 1, [0, 0], [10, 10])]
    clients[0]["title"] = "files-test"
    assert ea.place(clients, MONITORS, {}, 5, "files") is not None
    assert ea.place(clients, MONITORS, {}, 5, "other") is None


def test_kind_of_routes_by_class_and_browser_pid():
    assert kind_of("org.gnome.Calculator", 1, None) == "atspi"
    assert kind_of("org.gnome.Nautilus", 1, None) == "atspi"
    assert kind_of("libreoffice-writer", 1, None) == "atspi"
    assert kind_of("kitty", 1, None) == "none"
    assert kind_of("brave-origin", 9, 9) == "cdp"
    assert kind_of("brave-origin", 8, 9) is None
    assert kind_of("firefox", 1, None) is None


async def test_terminal_gives_one_editable_element_and_follows_the_window(monkeypatch):

    from deskpilot.observe import elements as router

    state = {"clients": [_client("k", 5, 1, [10, 20], [300, 200], **{"class": "kitty"})]}

    async def query(command):
        return {
            "clients": state["clients"],
            "monitors": MONITORS,
            "activewindow": {"address": "k"},
        }[command]

    monkeypatch.setattr(router.hypr, "query", query)
    terminal = router.TerminalElements(5, "t")
    (el,) = await terminal.list()
    assert (el.role, el.name, el.editable, el.rect) == ("terminal", "Terminal", True, Rect(10, 20, 300, 200))
    assert (await terminal.locate(el)).status == "same"
    assert (await terminal.focused()).id == el.id
    assert await terminal.reaches(50, 50) and not await terminal.reaches(5, 5)
    state["clients"] = [_client("k", 5, 1, [40, 20], [300, 200])]
    assert (await terminal.locate(el)).status == "moved"
    state["clients"] = []
    assert (await terminal.locate(el)).status == "gone" and await terminal.list() == ()


async def test_terminal_id_matches_the_parser_pattern_and_is_stable(monkeypatch):
    import re

    from deskpilot.observe import elements as router

    async def query(command):
        return {
            "clients": [_client("k", 5, 1, [10, 20], [300, 200], **{"class": "kitty"})],
            "monitors": MONITORS,
            "activewindow": {"address": "k"},
        }[command]

    monkeypatch.setattr(router.hypr, "query", query)
    terminal = router.TerminalElements(5, "t")
    (first,) = await terminal.list()
    (second,) = await terminal.list()
    assert re.fullmatch(r"[ea]\d+", first.id)
    assert first.id == second.id
    assert re.fullmatch(r"[ea]\d+", router.element_id("atspi|other|fp"))


async def test_slow_walk_serves_the_last_result_and_never_starts_a_second_walk(monkeypatch):
    import asyncio
    import time

    from deskpilot.observe import elements_atspi as mod

    el = mod.AtspiElements(1, None, "libreoffice")
    calls = []

    async def fake_placement():
        return None

    monkeypatch.setattr(el, "_placement", fake_placement)
    # no window: nothing is read and nothing is started
    assert await el.list() == ()
    assert el._walking is None

    class P:
        blocked = False
        address = "w1"

    async def placed():
        return P()

    monkeypatch.setattr(el, "_placement", placed)
    monkeypatch.setattr(mod, "LIST_TIMEOUT_S", 0.05)
    monkeypatch.setattr(el, "_element", lambda raw, p: raw)
    monkeypatch.setattr(el, "_hidden", lambda x, y, p: False)

    class Raw:
        role = "button"

        class rect:  # noqa: N801
            x = y = w = h = 0

    def slow_read():
        calls.append(1)
        time.sleep(0.3)
        return object(), [Raw()], False

    monkeypatch.setattr(el, "_read", slow_read)
    el._last = (time.monotonic(), object(), [Raw()], "w1")
    assert len(await el.list()) == 1  # the walk is too slow: the last result is served
    assert len(await el.list()) == 1  # still running: no second walk
    assert len(calls) == 1
    await asyncio.sleep(0.4)
    assert el._last is not None and len(calls) == 1
    # an old result, or one of another window, is not offered
    el._last = (time.monotonic() - 4, object(), [Raw()], "w1")
    el._walking = None
    assert await el.list() == ()
    el._last = (time.monotonic(), object(), [Raw()], "w2")
    el._walking = None
    assert await el.list() == ()
    el.close()


async def test_a_walk_cut_short_by_its_budget_is_partial_and_not_kept(monkeypatch):
    import asyncio

    from deskpilot.observe import elements_atspi as mod

    monkeypatch.setattr(mod, "WALK_BUDGET_S", -1.0)
    assert mod._walk(object(), (0, 0, 10, 10)) == ([], True)

    el = mod.AtspiElements(1, None, "libreoffice")
    done = asyncio.get_running_loop().create_future()
    done.set_result((object(), [], True))
    el._walked(done)
    assert el._last is None
    whole = asyncio.get_running_loop().create_future()
    whole.set_result((object(), [], False))
    el._walked(whole)
    assert el._last is not None
    el.close()


def test_reads_run_in_a_worker_process_that_is_restarted_when_it_dies():
    import os
    import signal

    from deskpilot.observe import elements_atspi as mod

    try:
        assert mod._call(("read", 1, None)) is None  # no such application
        assert mod._call(("fresh", 12345)) is None  # no such token
        first = mod._WORKER._proc.pid
        assert first != os.getpid()
        os.kill(first, signal.SIGKILL)
        mod._WORKER._proc.wait()
        assert mod._call(("focus", 1, None)) is None
        assert mod._WORKER._proc.pid != first
    finally:
        mod.stop_worker()


def test_worker_dies_with_a_killed_parent():
    import os
    import signal
    import subprocess
    import sys
    import time

    code = (
        "import time;from deskpilot.observe import elements_atspi as m;"
        "m._call(('read',1,None));print(m._WORKER._proc.pid,flush=True);time.sleep(60)"
    )
    parent = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        pid = int(parent.stdout.readline())
        assert os.path.exists(f"/proc/{pid}")
        parent.send_signal(signal.SIGKILL)
        parent.wait()
        end = time.monotonic() + 3
        while os.path.exists(f"/proc/{pid}") and time.monotonic() < end:
            time.sleep(0.05)
        assert not os.path.exists(f"/proc/{pid}")
    finally:
        parent.kill()


class _Fake:
    def __init__(self, role, name="", parent=None):
        self.role, self.name, self.parent, self.kids = role, name, parent, []
        if parent:
            parent.kids.append(self)

    def clear_cache(self): ...
    def get_role_name(self):
        return self.role

    def get_name(self):
        return self.name

    def get_description(self):
        return ""

    def get_parent(self):
        return self.parent

    def get_child_count(self):
        return len(self.kids)

    def get_child_at_index(self, i):
        return self.kids[i]


def _tree(monkeypatch):
    monkeypatch.setattr(ea, "_state", lambda node, state: True)
    monkeypatch.setattr(ea, "_extents", lambda node: (0, 0, 100, 20))
    window = _Fake("frame", "Sheet")
    combo = _Fake("combo box", "Name Box", window)
    return window, combo


def test_an_unnamed_editable_takes_the_name_of_its_nearest_named_parent(monkeypatch):
    window, combo = _tree(monkeypatch)
    inner = _Fake("text", "", combo)
    assert ea._label(inner, "text") == "Name Box"
    found, _ = ea._walk(window, (0, 0, 500, 500))
    assert {r.name for r in found if r.role == "text"} <= {"Name Box"}


def test_an_unnamed_editable_with_no_named_parent_gets_its_role_and_a_named_one_keeps_its_name(monkeypatch):
    window, _ = _tree(monkeypatch)
    loose = _Fake("text", "", window)  # the window itself is not used as a name
    assert ea._label(loose, "text") == "text"
    assert ea._label(_Fake("text", "Search", window), "text") == "Search"
    assert ea._label(_Fake("push button", "", window), "push button") == ""


def test_a_fresh_read_gives_the_same_name_as_the_list(monkeypatch):
    window, combo = _tree(monkeypatch)
    inner = _Fake("text", "", combo)
    monkeypatch.setattr(ea, "_state", lambda node, state: state != ea.Atspi.StateType.DEFUNCT)
    assert ea._read_fresh(inner)[:2] == ("text", "Name Box")


def test_an_unnamed_editable_with_no_named_parent_outside_a_document_is_not_listed(monkeypatch):
    window, _ = _tree(monkeypatch)
    _Fake("text", "", window)  # the cell address box of a sheet
    _Fake("text", "Search", window)
    found, _ = ea._walk(window, (0, 0, 500, 500))
    assert [(r.role, r.name) for r in found if r.role == "text"] == [("text", "Search")]


def test_an_unnamed_editable_inside_a_document_is_the_content_and_is_listed(monkeypatch):
    window, _ = _tree(monkeypatch)
    doc = _Fake("document text", "", window)
    _Fake("paragraph", "", doc)
    _Fake("text", "", doc)
    found, _ = ea._walk(window, (0, 0, 500, 500))
    assert sorted(r.name for r in found if r.role in ("paragraph", "text")) == ["paragraph", "text"]


def test_an_unnamed_terminal_is_listed(monkeypatch):
    window, _ = _tree(monkeypatch)
    _Fake("terminal", "", window)
    found, _ = ea._walk(window, (0, 0, 500, 500))
    assert [r.name for r in found if r.role == "terminal"] == ["terminal"]


def test_an_unnamed_editable_in_a_scroll_pane_is_content_and_is_listed(monkeypatch):
    window, _ = _tree(monkeypatch)
    pane = _Fake("scroll pane", "", window)
    _Fake("text", "", pane)
    found, _ = ea._walk(window, (0, 0, 500, 500))
    assert [r.name for r in found if r.role == "text" and r.name != "Name Box"] == ["text"]


def test_an_unnamed_read_only_text_is_still_listed(monkeypatch):
    window, _ = _tree(monkeypatch)
    _Fake("text", "", window)
    monkeypatch.setattr(ea, "_state", lambda node, state: state != ea.Atspi.StateType.EDITABLE)
    found, _ = ea._walk(window, (0, 0, 500, 500))
    assert "text" in [r.name for r in found]
