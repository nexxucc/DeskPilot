"""Puts the task's windows on workspace 9, reads the truth while the run goes on, disturbs, cleans up.

Only windows this class started (or that the agent opened during a run and that were new) are ever closed,
by pid. `Hypr` is the only door to the compositor, so tests pass a fake.
"""

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from bench.desktop import readers
from bench.desktop.judge import Verdict, judge
from bench.desktop.tasks import APPS, TREE, DesktopTask

WORKSPACE = "9"
POLL_S = 0.05
START_TIMEOUT_S = 60.0
ROOT_NAME = "Workspace"  # the name of the folder the Files tasks start in


def make_tree(root: Path, tree: dict = TREE) -> Path:
    """The folders of the Files tasks, made inside `root`. Nothing outside it is ever touched."""
    root.mkdir(parents=True, exist_ok=True)
    for name, below in tree.items():
        make_tree(root / name, below)
    return root


NICE_LEVEL = 10
NICE = f"nice -n {NICE_LEVEL} "  # the apps yield the CPU to the recogniser, the same for every system


class Hypr:
    """What the stage asks of the compositor. The real one shells out to hyprctl."""

    def __init__(self, run: Callable = subprocess.run) -> None:
        self.run = run

    def exec(self, command: str) -> None:
        lua = f'hl.dsp.exec_cmd("{NICE}{command}", {{ workspace = "{WORKSPACE} silent" }})'
        self.run(["hyprctl", "dispatch", lua], capture_output=True, timeout=5)

    def clients(self) -> list[readers.Window]:
        return readers.clients(self.run)

    def active(self) -> readers.Window | None:
        return readers.active_window(self.run)

    def move(self, address: str, x: int, y: int) -> None:
        lua = f'hl.dsp.window.move({{ x = {x}, y = {y}, window = "address:{address}" }})'
        self.run(["hyprctl", "dispatch", lua], capture_output=True, timeout=5)

    def cover(self, cover: str, over: readers.Window, rect: tuple[int, int, int, int]) -> None:
        """Make `cover` a floating window exactly over `rect` (x, y, w, h)."""
        x, y, w, h = rect
        for lua in (
            f'hl.dsp.window.float({{ action = "enable", window = "address:{cover}" }})',
            f'hl.dsp.window.resize({{ x = {w}, y = {h}, window = "address:{cover}" }})',
            f'hl.dsp.window.move({{ x = {x}, y = {y}, window = "address:{cover}" }})',
        ):
            self.run(["hyprctl", "dispatch", lua], capture_output=True, timeout=5)

    def close_window(self, address: str) -> None:
        lua = f'hl.dsp.window.close({{ window = "address:{address}" }})'
        self.run(["hyprctl", "dispatch", lua], capture_output=True, timeout=5)

    def focus(self, address: str) -> None:
        self.run(
            ["hyprctl", "dispatch", f'hl.dsp.focus({{ window = "address:{address}" }})'],
            capture_output=True,
            timeout=5,
        )


@dataclass
class Running:
    task: DesktopTask
    dir: Path
    windows: dict[str, readers.Window] = field(default_factory=dict)  # app name -> window
    socket: str = ""
    browser_pids: set[int] = field(default_factory=set)
    start_state: str = ""
    before: set[str] = field(default_factory=set)  # addresses present before the run


class Desktop:
    def __init__(self, hypr: Hypr | None = None, tmp: Path | None = None, browser_pids=lambda: set()) -> None:
        self.hypr = hypr or Hypr()
        self.tmp = tmp or Path(tempfile.gettempdir())
        self.browser_pids = browser_pids
        self.atspi = readers.atspi_app
        self.started: set[int] = (
            set()
        )  # pids of the windows the harness opened; the agent may treat them as its own
        self.current: Running | None = None
        self.warm = None  # async callable: lists the elements of the front window, as the agent does

    async def _start(self, run: Running, app: str) -> None:
        cls, command = APPS[app]
        command = command.format(root=run.dir / ROOT_NAME, socket=run.socket, dir=run.dir)
        if app == "kitty":
            command += " env PS1='$ ' sh"
        seen = {w.address for w in self.hypr.clients()}
        if app == "calculator" and any(_is(app, w.cls) for w in self.hypr.clients()):
            # one process serves all its windows: a second start would only raise the old window
            raise RuntimeError("a Calculator window is already open: close it before the run")
        self.hypr.exec(command)
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline:
            new = [w for w in self.hypr.clients() if w.address not in seen and _is(app, w.cls)]
            if new:
                run.windows[app] = new[0]
                self.started.add(new[0].pid)
                self.hypr.focus(new[0].address)
                return
            await asyncio.sleep(0.2)
        raise TimeoutError(f"{app} did not appear")

    async def _ready(self, timeout_s: float = 45.0) -> None:
        """Wait until the front window lists cells: a new Calc window lists nothing, then only menus."""
        from deskpilot.observe.elements import DesktopElements

        source = DesktopElements()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if any(e.role == "table cell" for e in await source.list()):
                return
            await asyncio.sleep(0.5)
        raise TimeoutError("the spreadsheet window listed no cells")

    async def _listed(self, timeout_s: float = 20.0) -> None:
        """Ask the agent's own element provider until the front window lists something: its first walk of a
        new window can come back empty, and the first call of the run would then be made blind."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if await self.warm():
                return
            await asyncio.sleep(0.3)
        raise TimeoutError("the front window listed no elements")

    async def prepare(self, task: DesktopTask, run_id: str) -> Running:
        directory = Path(tempfile.mkdtemp(prefix=f"dp-{run_id}-", dir=self.tmp))
        make_tree(directory / ROOT_NAME)
        run = Running(task, directory, socket=str(directory / "kitty.sock"), browser_pids=self.browser_pids())
        run.before = {w.address for w in self.hypr.clients()}
        try:
            for app in task.start:
                if app != "browser":
                    await self._start(run, app)
                    if app == "calc":
                        await self._ready()
        except BaseException:
            self.close(run)
            await self.gone(run)
            raise
        if self.warm and task.start != ("browser",):  # a blank demo page legitimately lists nothing
            try:
                await self._listed()
            except BaseException:
                self.close(run)
                await self.gone(run)
                raise
        if task.start[-1] == "browser":  # the demo browser is in front at the start
            front = next((w for w in self.hypr.clients() if w.pid in run.browser_pids), None)
            if front:
                self.hypr.focus(front.address)
                await asyncio.sleep(0.3)
        run.start_state = task.begin
        self.current = run
        return run

    async def gone(self, run: Running, timeout_s: float = 15.0) -> None:
        """Wait until every window this run started is really gone, so the next run starts clean."""
        mine = {w.address for w in run.windows.values()}
        deadline = time.monotonic() + timeout_s
        while mine and time.monotonic() < deadline:
            if not mine & {w.address for w in self.hypr.clients()}:
                return
            await asyncio.sleep(0.1)
        if mine & {w.address for w in self.hypr.clients()}:
            raise RuntimeError("a window of the run did not close")

    def sees(self) -> tuple[str | None, bool] | None:
        """What a model looking at the screen would see now: the truth of the front app and whether a
        window of the harness lies over it. None when no run is on."""
        run = self.current
        if run is None:
            return None
        cover = run.windows.get("cover")
        covered = cover is not None and any(w.address == cover.address for w in self.hypr.clients())
        return self.read(run), covered

    def read(self, run: Running) -> str | None:
        """One reading of the truth, or None when it cannot be read just now."""
        task, wins = run.task, run.windows
        try:
            if task.reader == "active":
                return readers.active_state(self.hypr.active(), run.browser_pids)
            if task.reader == "line":
                line = readers.kitty_line(run.socket)
                return line and line.lower()  # speech has no case: the recogniser decides capitals
            if task.reader == "folder":  # the title of Files' window is the folder's name
                mine = wins[task.start[-1]].address
                return next((w.title for w in self.hypr.clients() if w.address == mine), None)
            app = self.atspi(wins[task.start[-1]].pid)
            if app is None:
                return None
            return {
                "display": readers.calculator_display,
                "cell": readers.sheet_cell,
            }[task.reader](app)
        except Exception:
            return None

    async def disturb(self, run: Running, kind: str) -> None:
        """Called once, when the model is first asked: the window the task is about is moved or covered."""
        target = next(w for w in self.hypr.clients() if w.address == run.windows[run.task.start[-1]].address)
        if kind == "move":
            self.hypr.move(target.address, 40, 40)
            return
        seen = {w.address for w in self.hypr.clients()}
        cls, command = APPS["kitty"]
        self.hypr.exec(command.format(socket=run.socket + ".cover") + " sleep 60")
        for _ in range(100):
            new = [w for w in self.hypr.clients() if w.address not in seen and _is("kitty", w.cls)]
            if new:
                run.windows["cover"] = new[0]
                self.hypr.cover(new[0].address, target, (*target.at, *target.size))
                self.hypr.focus(target.address)  # the covered window stays the active one
                return
            await asyncio.sleep(0.05)

    async def lift(self, run: Running, after_s: float) -> None:
        """Take the cover away `after_s` seconds from now."""
        await asyncio.sleep(after_s)
        cover = run.windows.get("cover")
        if cover is not None:
            _kill(cover.pid)  # the cover is a window this run started
            await asyncio.sleep(0.2)
            self.hypr.focus(run.windows[run.task.start[-1]].address)  # the covered window is active again

    async def watch(
        self, run: Running, until: Callable[[], bool], now: Callable[[], int] = time.monotonic_ns
    ) -> list[tuple[int, str | None]]:
        """Reads the truth every 50 ms until `until()` says the run is over."""
        series: list[tuple[int, str | None]] = []
        while not until():
            series.append((now(), self.read(run)))
            await asyncio.sleep(POLL_S)
        series.append((now(), self.read(run)))
        return series

    def score(self, run: Running, series) -> Verdict:
        task = run.task
        return judge(series, run.start_state, task.goal, task.step_ok)

    def close(self, run: Running) -> None:
        """Close what the run opened: the windows started for it and new windows of allowed apps.

        Files and LibreOffice run one process for all their windows, so a window whose process also owns
        a window from before the run is closed through the compositor and the process is left alone.
        Anything else is ended by pid.
        """
        mine = {w.pid for w in run.windows.values()}
        every = self.hypr.clients()
        shared = {w.pid for w in every if w.address in run.before}
        for w in every:
            if w.address in run.before or not (w.pid in mine or _allowed_new(w.cls)):
                continue
            if w.pid in shared:
                self.hypr.close_window(w.address)
            else:
                _kill(w.pid)
        self.started -= {w.pid for w in run.windows.values()}
        if self.current is run:
            self.current = None
        shutil.rmtree(run.dir, ignore_errors=True)


def _is(app: str, cls: str) -> bool:
    want = APPS[app][0]
    return cls.startswith("libreoffice") if app == "calc" else cls == want


def _allowed_new(cls: str) -> bool:
    return any(_is(name, cls) for name in APPS)


def _kill(pid: int) -> None:
    try:
        os.kill(pid, 15)
    except ProcessLookupError:
        pass


async def run_task(
    desktop: Desktop, task: DesktopTask, run_id: str, act: Callable[[Running], Awaitable[None]]
):
    """Prepare, let `act` carry out the run while the truth is polled, score, clean up."""
    run = await desktop.prepare(task, run_id)
    over = asyncio.Event()
    try:

        async def go() -> None:
            try:
                await act(run)
            finally:
                over.set()

        job = asyncio.create_task(go())
        series = await desktop.watch(run, over.is_set)
        await job
        return desktop.score(run, series), series
    finally:
        desktop.close(run)


__all__ = ["Desktop", "Hypr", "Running", "make_tree", "run_task", "json"]
