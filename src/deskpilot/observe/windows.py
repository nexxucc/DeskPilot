"""Which window is active, whether it may be seen, and whether a point still belongs to it.

Identity comes from the compositor (class + pid), never from a title or from pixels. Only the
class of an allowed window is ever reported; any other window is just "other".
Browser and terminal windows count only when they belong to a process this program started.
"""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import os
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from deskpilot.observe import hypr

# app name -> (class patterns, own process only)
APPS: dict[str, tuple[tuple[str, ...], bool]] = {
    "files": (("org.gnome.nautilus",), False),
    "calculator": (("org.gnome.calculator",), False),
    "libreoffice": (("libreoffice*",), False),
    "kitty": (("kitty",), True),
    "browser": (("brave*", "chromium*", "google-chrome*", "firefox*"), True),
}


def safe_title(title: str, home: str | None = None, limit: int = 60) -> str:
    """The only way a window title is allowed to leave this module: the home directory path becomes
    "~" and the text is cut to `limit` characters. Callers pass titles of allowed windows only."""
    home = home if home is not None else os.path.expanduser("~")
    if home and home != "/":
        title = title.replace(home, "~")
    return title[:limit]


@dataclass(frozen=True)
class Window:
    window_id: str  # the compositor's stable id, as the hex string grim takes
    address: str
    app: str  # allowed app name, or "other"
    pid: int
    workspace: int
    monitor: int
    x: int
    y: int
    w: int
    h: int
    floating: bool
    fullscreen: bool
    visible: bool
    mapped: bool
    focus_rank: int  # 0 = most recently focused
    allowed: bool = False
    title: str = ""  # only for an allowed window, through safe_title

    def contains(self, x: int, y: int) -> bool:
        return self.x <= x < self.x + self.w and self.y <= y < self.y + self.h


@dataclass(frozen=True)
class Desktop:
    """One reading of the compositor. `active` is None when nothing has focus."""

    seq: int
    windows: tuple[Window, ...]
    active: Window | None
    shown_workspaces: frozenset[int]  # what is on screen now: each monitor's workspace, and special ones

    @property
    def active_allowed(self) -> Window | None:
        return self.active if self.active is not None and self.active.allowed else None

    def window(self, window_id: str) -> Window | None:
        return next((w for w in self.windows if w.window_id == window_id), None)


@dataclass
class Policy:
    """The allow list. `apps` can be shortened by the user; `own_pids` are processes we started."""

    apps: tuple[str, ...] = tuple(APPS)
    own_pids: Callable[[], Iterable[int]] = field(default=lambda: ())

    def classify(self, cls: str, pid: int, parent_of: Callable[[int], int] | None = None) -> str:
        cls = cls.lower()
        for app in self.apps:
            patterns, own_only = APPS[app]
            if any(fnmatch.fnmatchcase(cls, p) for p in patterns):
                return app if (not own_only or self._is_ours(pid, parent_of or parent_pid)) else "other"
        return "other"

    def _is_ours(self, pid: int, parent_of: Callable[[int], int]) -> bool:
        ours = set(self.own_pids())
        for _ in range(32):  # a process tree is never this deep
            if pid in ours:
                return True
            if pid <= 1:
                return False
            pid = parent_of(pid)
        return False


def parent_pid(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            return int(f.read().rsplit(b")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        return 0


def read_desktop(
    clients: list[dict],
    monitors: list[dict],
    active: dict | None,
    policy: Policy,
    seq: int = 0,
    parent_of: Callable[[int], int] | None = None,
) -> Desktop:
    """Pure: turn the three compositor answers into a `Desktop`."""
    windows = []
    for c in clients:
        app = policy.classify(c.get("class", ""), int(c.get("pid", 0)), parent_of)
        if app == "libreoffice" and str(c.get("class", "")).lower() == "libreoffice-calc":
            app = "libreoffice-calc"  # the spreadsheet: Return commits a cell there
        (x, y), (w, h) = c.get("at", (0, 0)), c.get("size", (0, 0))
        windows.append(
            Window(
                window_id=str(c.get("stableId", "")),
                address=str(c.get("address", "")),
                app=app,
                pid=int(c.get("pid", 0)),
                workspace=int(c.get("workspace", {}).get("id", 0)),
                monitor=int(c.get("monitor", 0)),
                x=int(x),
                y=int(y),
                w=int(w),
                h=int(h),
                floating=bool(c.get("floating")),
                fullscreen=bool(c.get("fullscreen")),
                visible=bool(c.get("visible", True)),
                mapped=bool(c.get("mapped", True)) and not c.get("hidden", False),
                focus_rank=int(c.get("focusHistoryID", 99)),
                allowed=app != "other",
                title=safe_title(c.get("title", "")) if app != "other" else "",
            )
        )
    shown: set[int] = set()
    for m in monitors:
        shown.add(int(m.get("activeWorkspace", {}).get("id", 0)))
        if (special := int(m.get("specialWorkspace", {}).get("id", 0) or 0)) != 0:
            shown.add(special)
    wid = str((active or {}).get("stableId", "")) if active else ""
    current = next((w for w in windows if w.window_id == wid), None) if wid else None
    return Desktop(seq, tuple(windows), current, frozenset(shown))


# ---- point guard -------------------------------------------------------------------------------


def covers(desktop: Desktop, target: Window, x: int, y: int) -> bool:
    """True if some other window may be drawn above `target` at the screen point (x, y).

    Stacking is not reported, so this is careful: any other mapped window that contains the point
    on a shown workspace counts when it is fullscreen, floating over a tiled target, on a special
    workspace over a normal one, or was focused more recently than the target (focus raises)."""
    for o in desktop.windows:
        if o.window_id == target.window_id or not o.mapped or o.workspace not in desktop.shown_workspaces:
            continue
        if o.fullscreen and o.workspace == target.workspace:
            return True  # a fullscreen window hides the whole workspace
        if not o.contains(x, y):
            continue
        if (
            o.fullscreen
            or (o.workspace < 0 and target.workspace >= 0)
            or (o.floating and not target.floating)
            or o.focus_rank < target.focus_rank
        ):
            return True
    return False


def point_reason(desktop: Desktop, window_id: str, x: int, y: int) -> str | None:
    """None if input at (x, y) lands in `window_id`; otherwise "gone" or "covered"."""
    win = desktop.window(window_id)
    if win is None or not win.mapped or not win.allowed:
        return "gone"
    if win.workspace not in desktop.shown_workspaces or not win.contains(x, y):
        return "covered"
    return "covered" if covers(desktop, win, x, y) else None


# ---- events -------------------------------------------------------------------------------------

# Events after which the window list can have changed. Title changes cannot, so they are left out.
CHANGING = frozenset(
    {
        "activewindowv2",
        "openwindow",
        "closewindow",
        "movewindowv2",
        "workspacev2",
        "fullscreen",
        "changefloatingmode",
        "activespecialv2",
        "focusedmonv2",
        "monitoraddedv2",
        "monitorremovedv2",
        "configreloaded",
    }
)


def parse_event(line: str) -> tuple[str, str] | None:
    name, sep, data = line.rstrip("\n").partition(">>")
    return (name, data) if sep else None


def is_relevant(line: str) -> bool:
    parsed = parse_event(line)
    return parsed is not None and parsed[0] in CHANGING


def event_socket_path() -> str:
    return f"{os.environ['XDG_RUNTIME_DIR']}/hypr/{os.environ['HYPRLAND_INSTANCE_SIGNATURE']}/.socket2.sock"


class WindowTracker:
    """Keeps the newest `Desktop`. Events trigger a re-read; a slow poll (4 Hz) covers a missed event."""

    def __init__(
        self,
        policy: Policy | None = None,
        query: Callable[[str], Awaitable[Any]] = hypr.query,
        poll_s: float = 0.25,
    ) -> None:
        self.policy = policy or Policy()
        self._query = query
        self.poll_s = poll_s
        self.desktop = Desktop(0, (), None, frozenset())
        self._changed = asyncio.Event()
        self._lock = asyncio.Lock()
        self._dirty = asyncio.Event()
        self._tasks: list[asyncio.Task] = []
        self._version = 0
        self.listeners: list[Callable[[Desktop], None]] = []

    async def refresh(self) -> Desktop:
        """One reading at a time, so that an older answer never replaces a newer one. A caller always
        gets a reading whose queries started after the call."""
        async with self._lock:
            return await self._refresh()

    async def _refresh(self) -> Desktop:
        clients, monitors, active = await asyncio.gather(
            self._query("clients"), self._query("monitors"), self._query("activewindow")
        )
        # an empty activewindow answer is {} on this version
        new = read_desktop(clients, monitors, active or None, self.policy, self._version + 1)
        if _same(new, self.desktop):
            return self.desktop
        self._version += 1
        self.desktop = new
        self._changed.set()
        for fn in self.listeners:
            fn(new)
        return new

    async def reason(self, window_id: str, x: int, y: int) -> str | None:
        """The guard at dispatch: read the compositor now, then say whether input at the screen point
        (x, y) lands in `window_id`. None = yes; "gone" or "covered" = drop the command.
        If the compositor cannot be read, the point is not trusted ("gone")."""
        try:
            desktop = await self.refresh()
        except Exception:
            return "gone"
        return point_reason(desktop, window_id, x, y)

    async def active_reason(self, window_id: str) -> str | None:
        """For keys and text, which have no point: is `window_id` still the window that has the focus?"""
        try:
            desktop = await self.refresh()
        except Exception:
            return "gone"
        win = desktop.window(window_id)
        if win is None or not win.mapped or not win.allowed:
            return "gone"
        return None if desktop.active is not None and desktop.active.window_id == window_id else "covered"

    async def changed(self, since: int) -> Desktop:
        """Wait for a `Desktop` newer than `since` (its `seq`)."""
        while self.desktop.seq <= since:
            self._changed.clear()
            if self.desktop.seq > since:
                break
            await self._changed.wait()
        return self.desktop

    async def start(self) -> None:
        await self.refresh()
        self._tasks = [asyncio.create_task(self._read_events()), asyncio.create_task(self._refresher())]

    async def _read_events(self) -> None:
        while True:
            try:
                reader, writer = await asyncio.open_unix_connection(event_socket_path())
                try:
                    while line := await reader.readline():
                        if is_relevant(line.decode(errors="replace")):
                            self._dirty.set()
                finally:
                    writer.close()
            except (OSError, KeyError):
                pass
            await asyncio.sleep(1)  # socket lost: the poll below keeps things right meanwhile

    async def _refresher(self) -> None:
        while True:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._dirty.wait(), self.poll_s)
            self._dirty.clear()
            with contextlib.suppress(Exception):  # a failed query keeps the last reading
                await self.refresh()

    async def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []


def _same(a: Desktop, b: Desktop) -> bool:
    """Equal apart from `seq`. focus_rank is part of a window, so a focus change counts."""
    return a.windows == b.windows and a.active == b.active and a.shown_workspaces == b.shown_workspaces
