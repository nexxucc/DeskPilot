"""`open "app"` for the allowed apps: start it (or find its window), focus it, wait until it can be seen.

Kitty and the browser are always processes of our own, started here, so that the window policy
accepts them. The other apps are the user's usual ones and are found if already open.
"""

from __future__ import annotations

import asyncio
import contextlib
import subprocess
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence

from deskpilot.observe.capture import CaptureError
from deskpilot.observe.windows import Window, WindowTracker

ALIASES = {
    "files": "files", "file manager": "files", "nautilus": "files", "folder": "files",
    "calculator": "calculator", "calc": "calculator",
    "libreoffice": "libreoffice", "writer": "libreoffice", "office": "libreoffice",
    "kitty": "kitty", "terminal": "kitty", "console": "kitty",
    "browser": "browser", "web browser": "browser",
}  # fmt: skip

DEFAULT_ARGV: dict[str, tuple[str, ...]] = {
    "files": ("nautilus", "--new-window"),
    "calculator": ("gnome-calculator",),
    "libreoffice": ("libreoffice", "--writer"),
    "kitty": ("kitty",),
}


async def _hypr_focus(address: str) -> None:
    proc = await asyncio.create_subprocess_exec(
        "hyprctl", "dispatch", f'hl.dsp.focus({{ window = "address:{address}" }})',
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )  # fmt: skip
    await proc.wait()


class DesktopOpener:
    """Implements the executor's `Opener` (open_app, goto)."""

    def __init__(
        self,
        tracker: WindowTracker,
        navigate: Callable[[str], Awaitable[None]],
        apps: Mapping[str, Sequence[str]] | None = None,
        spawn: Callable[[Sequence[str]], subprocess.Popen] | None = None,
        focus: Callable[[str], Awaitable[None]] = _hypr_focus,
        ready: Callable[[str], Awaitable[None]] | None = None,
        timeout_s: float = 8.0,
        schemes: tuple[str, ...] = ("http", "https"),
    ) -> None:
        self.tracker = tracker
        self.navigate = navigate
        self.apps = {**DEFAULT_ARGV, **{k: tuple(v) for k, v in (apps or {}).items()}}
        self._spawn = spawn or _spawn
        self._focus = focus
        self._ready = ready or (lambda wid: _until_capturable(tracker, wid))
        self.timeout_s = timeout_s
        self.schemes = schemes
        self._children: list[subprocess.Popen] = []
        tracker.policy.own_pids = self.own_pids

    def own_pids(self) -> list[int]:
        self._children = [c for c in self._children if c.poll() is None]
        return [c.pid for c in self._children]

    def close(self) -> None:
        """Ends only what this object started."""
        for child in self._children:
            with contextlib.suppress(Exception):
                child.terminate()

    def _window_of(self, app: str, exclude: set[str] = frozenset()) -> Window | None:
        found = [
            w
            for w in self.tracker.desktop.windows
            if w.app == app and w.mapped and w.window_id not in exclude
        ]
        return min(found, key=lambda w: w.focus_rank) if found else None

    async def open_app(self, name: str) -> None:
        app = ALIASES.get(" ".join(name.lower().split()))
        if app is None or app not in self.tracker.policy.apps:
            raise ValueError("app is not on the allow list")
        await self.tracker.refresh()
        window = self._window_of(app)
        if window is None:
            argv = self.apps.get(app)
            if argv is None:
                raise ValueError("app cannot be started from here")
            known = {w.window_id for w in self.tracker.desktop.windows}
            self._children.append(self._spawn(argv))
            window = await self._wait(lambda: self._window_of(app, known))
        await self._focus(window.address)
        await self._wait(lambda: (a := self.tracker.desktop.active) and a.window_id == window.window_id and a)
        await self._ready(window.window_id)

    async def _wait(self, probe: Callable[[], object]):
        deadline = time.monotonic() + self.timeout_s
        while True:
            await self.tracker.refresh()
            if result := probe():
                return result
            if time.monotonic() > deadline:
                raise TimeoutError("the window did not appear")
            await asyncio.sleep(0.05)

    async def goto(self, url: str) -> None:
        from urllib.parse import urlsplit

        if "://" not in url:
            url = "https://" + url
        if urlsplit(url).scheme.lower() not in self.schemes:
            raise ValueError("this kind of address is not allowed")
        await self.navigate(url)


def _spawn(argv: Sequence[str]) -> subprocess.Popen:
    return subprocess.Popen(
        list(argv), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )  # fmt: skip


async def _until_capturable(tracker: WindowTracker, window_id: str, timeout_s: float = 3.0) -> None:
    """A new window cannot be captured for its first ~200 ms."""
    from deskpilot.observe.window_capture import WindowCapture

    capture, deadline = WindowCapture(tracker), time.monotonic() + timeout_s
    while True:
        try:
            await capture.grab(window_id)
            return
        except CaptureError:
            if time.monotonic() > deadline:
                raise
            await asyncio.sleep(0.05)
