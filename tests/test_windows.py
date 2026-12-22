import asyncio

from deskpilot.observe import windows as W


def client(sid, cls, pid, ws=1, at=(0, 0), size=(800, 600), floating=False, fs=0, rank=0, mapped=True):
    return {
        "stableId": sid,
        "address": "0x" + sid,
        "class": cls,
        "pid": pid,
        "workspace": {"id": ws},
        "monitor": 0,
        "at": list(at),
        "size": list(size),
        "floating": floating,
        "fullscreen": fs,
        "hidden": False,
        "mapped": mapped,
        "visible": True,
        "focusHistoryID": rank,
    }


MON = [{"activeWorkspace": {"id": 1}, "specialWorkspace": {"id": 0}}]
PARENT = {300: 200, 200: 100, 100: 1, 999: 1}.get


def pol(own=(100,), apps=tuple(W.APPS)):
    return W.Policy(apps=apps, own_pids=lambda: own)


def desk(clients, active="a", policy=None, monitors=MON):
    act = {"stableId": active} if active else None
    return W.read_desktop(clients, monitors, act, policy or pol(), 1, lambda p: PARENT(p, 1))


def test_allowed_native_apps_by_class():
    d = desk(
        [
            client("a", "org.gnome.Nautilus", 5),
            client("b", "org.gnome.Calculator", 6),
            client("c", "libreoffice-writer", 7),
            client("d", "someotherapp", 8),
        ]
    )
    assert [w.app for w in d.windows] == ["files", "calculator", "libreoffice", "other"]
    assert d.active_allowed.app == "files"


def test_browser_and_kitty_only_when_ours():
    d = desk(
        [
            client("a", "kitty", 300),
            client("b", "kitty", 999),
            client("c", "brave-browser", 200),
            client("d", "brave-browser", 999),
        ]
    )
    assert [w.app for w in d.windows] == ["kitty", "other", "browser", "other"]


def test_active_not_allowed_gives_no_allowed_window():
    d = desk([client("a", "someotherapp", 8), client("b", "org.gnome.Calculator", 6)], active="a")
    assert d.active is not None and d.active_allowed is None


def test_apps_can_be_shortened():
    d = desk(
        [client("a", "org.gnome.Nautilus", 5), client("b", "org.gnome.Calculator", 6)],
        policy=pol(apps=("calculator",)),
    )
    assert [w.app for w in d.windows] == ["other", "calculator"]


def test_no_active_window():
    assert desk([client("a", "kitty", 300)], active=None).active is None


def test_point_guard_same_window_ok_and_gone():
    d = desk([client("a", "org.gnome.Calculator", 6, size=(400, 400))])
    assert W.point_reason(d, "a", 10, 10) is None
    assert W.point_reason(d, "zz", 10, 10) == "gone"
    assert W.point_reason(d, "a", 500, 10) == "covered"  # outside its own rectangle


def test_point_guard_other_workspace_is_covered():
    d = desk([client("a", "org.gnome.Calculator", 6, ws=9)])
    assert W.point_reason(d, "a", 10, 10) == "covered"


def test_point_guard_floating_window_above():
    d = desk(
        [
            client("a", "org.gnome.Calculator", 6, rank=1),
            client("b", "org.gnome.Nautilus", 5, floating=True, at=(100, 100), size=(200, 200), rank=0),
        ]
    )
    assert W.point_reason(d, "a", 10, 10) is None
    assert W.point_reason(d, "a", 150, 150) == "covered"
    assert W.point_reason(d, "b", 150, 150) is None


def test_point_guard_fullscreen_elsewhere_covers_everything():
    d = desk(
        [
            client("a", "org.gnome.Calculator", 6, size=(400, 400)),
            client("b", "someotherapp", 8, fs=2, size=(1920, 1080), rank=0),
        ]
    )
    assert W.point_reason(d, "a", 10, 10) == "covered"


def test_point_guard_closed_or_unmapped_is_gone():
    d = desk([client("a", "org.gnome.Calculator", 6, mapped=False)])
    assert W.point_reason(d, "a", 10, 10) == "gone"


def test_point_guard_unallowed_window_is_gone():
    d = desk([client("a", "someotherapp", 8)])
    assert W.point_reason(d, "a", 10, 10) == "gone"


def test_special_workspace_shown_covers_nothing_by_itself_but_counts_as_shown():
    mon = [{"activeWorkspace": {"id": 1}, "specialWorkspace": {"id": -98}}]
    d = desk([client("a", "org.gnome.Calculator", 6, ws=-98)], monitors=mon)
    assert W.point_reason(d, "a", 10, 10) is None


def test_event_parsing_recorded_lines():
    lines = [
        "activewindowv2>>55e97103e550\n",
        "openwindow>>55e9,9,kitty,a title\n",
        "closewindow>>55e9\n",
        "movewindowv2>>55e9,2,2\n",
        "workspacev2>>2,2\n",
        "windowtitlev2>>55e9,x\n",
        "submap>>\n",
        "fullscreen>>1\n",
        "garbage\n",
        "createworkspacev2>>3,3\n",
    ]
    assert [W.is_relevant(x) for x in lines] == [
        True,
        True,
        True,
        True,
        True,
        False,
        False,
        True,
        False,
        False,
    ]
    assert W.parse_event(lines[1]) == ("openwindow", "55e9,9,kitty,a title")


def test_tracker_refreshes_and_reports_changes():
    answers = {
        "clients": [client("a", "org.gnome.Calculator", 6)],
        "monitors": MON,
        "activewindow": {"stableId": "a"},
    }

    async def query(cmd):
        return answers[cmd]

    async def run():
        t = W.WindowTracker(pol(), query)
        first = await t.refresh()
        assert first.seq == 1 and first.active_allowed.app == "calculator"
        assert (await t.refresh()).seq == 1  # nothing changed, same reading
        answers["activewindow"] = {}
        waiter = asyncio.create_task(t.changed(1))
        await asyncio.sleep(0)
        await t.refresh()
        assert (await asyncio.wait_for(waiter, 1)).active is None

    asyncio.run(run())


def test_tracker_keeps_last_reading_when_query_fails():
    async def query(cmd):
        raise OSError("no compositor")

    async def run():
        t = W.WindowTracker(pol(), query, poll_s=0.01)
        try:
            await t.refresh()
        except OSError:
            pass
        assert t.desktop.seq == 0

    asyncio.run(run())


def test_tracker_reason_reads_the_compositor_at_the_moment_of_the_check():
    answers = {
        "clients": [client("a", "org.gnome.Calculator", 6)],
        "monitors": MON,
        "activewindow": {"stableId": "a"},
    }

    async def query(cmd):
        if answers is None:
            raise OSError("down")
        return answers[cmd]

    async def run():
        t = W.WindowTracker(pol(), query)
        assert await t.reason("a", 10, 10) is None
        answers["clients"] = [client("a", "org.gnome.Calculator", 6, ws=9)]  # moved away since the snapshot
        assert await t.reason("a", 10, 10) == "covered"
        answers["clients"] = []
        assert await t.reason("a", 10, 10) == "gone"

    asyncio.run(run())


def test_floating_above_maximised_window_is_covered():
    d = desk(
        [
            client("a", "org.gnome.Calculator", 6, size=(1000, 800), fs=1, rank=1),
            client("b", "org.gnome.Nautilus", 5, floating=True, at=(100, 100), size=(200, 200), rank=0),
        ]
    )
    assert W.point_reason(d, "a", 150, 150) == "covered"
    assert W.point_reason(d, "a", 800, 700) is None  # a fullscreen=1 target is not hidden by itself


def test_recently_focused_overlapping_floating_window_may_be_above():
    clients = [
        client("a", "org.gnome.Calculator", 6, floating=True, size=(300, 300), rank=1),
        client("b", "org.gnome.Nautilus", 5, floating=True, at=(100, 100), size=(300, 300), rank=0),
    ]
    d = desk(clients)
    assert W.point_reason(d, "a", 150, 150) == "covered"
    assert W.point_reason(d, "a", 50, 50) is None
    assert W.point_reason(d, "b", 150, 150) is None


def test_shown_special_workspace_is_above_normal_ones():
    mon = [{"activeWorkspace": {"id": 1}, "specialWorkspace": {"id": -98}}]
    d = desk(
        [
            client("a", "org.gnome.Calculator", 6, rank=0),
            client("s", "org.gnome.Nautilus", 5, ws=-98, rank=1),
        ],
        monitors=mon,
    )
    assert W.point_reason(d, "a", 10, 10) == "covered"


def test_overlapping_refreshes_never_let_an_older_reading_win():
    state = {"n": 0}
    gate = asyncio.Event

    async def run():
        release = gate()

        async def query(cmd):
            if cmd == "clients":
                state["n"] += 1
                if state["n"] == 1:  # the first reading is slow and old
                    await release.wait()
                    return [client("old", "org.gnome.Calculator", 6)]
                return [client("new", "org.gnome.Calculator", 6)]
            return {"monitors": MON, "activewindow": {}}[cmd]

        t = W.WindowTracker(pol(), query)
        first = asyncio.create_task(t.refresh())
        await asyncio.sleep(0.01)
        second = asyncio.create_task(t.reason("new", 10, 10))
        await asyncio.sleep(0.01)
        release.set()
        await first
        assert await second is None  # it waited, then read after its own call
        assert t.desktop.window("new") is not None

    asyncio.run(run())


def test_title_only_for_allowed_windows_with_home_replaced_and_cut(monkeypatch):
    monkeypatch.setenv("HOME", "/home/someone")
    long = "/home/someone/docs/" + "x" * 100
    a = client("a", "org.gnome.Calculator", 6)
    a["title"] = long
    b = client("b", "someapp", 8)
    b["title"] = "secret"
    d = desk([a, b])
    assert d.window("a").title.startswith("~/docs/x") and len(d.window("a").title) == 60
    assert d.window("b").title == ""
    assert W.safe_title("/home/someone", "/home/someone") == "~"


def test_calc_window_is_told_apart_from_other_libreoffice_windows():
    d = desk([client("a", "libreoffice-calc", 5), client("b", "libreoffice-writer", 6)])
    assert [w.app for w in d.windows] == ["libreoffice-calc", "libreoffice"]
    assert all(w.allowed for w in d.windows)
