"""The agent, wired together. Instructions are typed, one per line, or spoken with --voice.

    python -m deskpilot.main --launch-browser [--url URL] [--apps files,kitty,...] [--voice]
        [--replay BASE_URL] [--trace PATH]

Without --apps the share prompt appears once, at start: pick the demo browser window. With it the allowed
windows are grabbed one at a time and there is no prompt. Pressing Escape twice on a physical keyboard
stops everything.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deskpilot.execute.executor import Executor
from deskpilot.execute.guards import SentFrames
from deskpilot.infer.client import ModelClient, data_dir
from deskpilot.infer.scheduler import Config, Scheduler
from deskpilot.listen.stop import is_stop
from deskpilot.observe.gate import ScreenWatcher, match_patch
from deskpilot.observe.privacy import WindowProof
from deskpilot.state import Intent, Slot, Snapshot, normalise, now_ns
from deskpilot.trace import Tracer


@dataclass
class Screen:
    """Everything that touches the machine. One of these lives for the whole session."""

    elements: Any  # ElementProvider, with window(), goto() and the privacy pattern
    capture: Any  # ScreenCapture
    device: Any  # InputDevice
    takeover: Any  # execute.guards.Takeover
    pointer: Any  # execute.guards.Pointer
    proof: WindowProof | None = None
    source: Any = None  # a ScreenSource of its own (the desktop watcher); else the browser watcher is made
    windows: Any = None  # the window tracker: the executor asks it before every input
    grabber: Any = None  # grabs one window by id (the desktop baselines use it)
    opener: Any = None  # the executor's Opener; else the browser one is made from `elements.goto`

    def watcher(self) -> Any:
        if self.source is not None:
            return self.source
        return ScreenWatcher(self.capture, self.elements, proof=self.proof, window=self.elements.window)


class TypedSpeech:
    """A `SpeechSource` fed with text: every instruction arrives complete."""

    def __init__(self) -> None:
        self.lines: asyncio.Queue[str | None] = asyncio.Queue()
        self._rev = 0

    def intent(self, text: str) -> Intent:
        self._rev += 1
        now = now_ns()
        relation = "cancels" if is_stop(text) else "new"
        return Intent(self._rev, self._rev, text, "FINAL", relation, now, now)

    async def run(self, out: Slot[Intent]) -> None:
        """Until a None is queued."""
        while (line := await self.lines.get()) is not None:
            if normalise(line):
                out.put(self.intent(line.strip()))


async def trace_intents(intents: Slot[Intent], emit: Callable[..., None]) -> None:
    """One `intent` event per new text or state, whatever produces the speech."""
    version, seen = 0, None
    while True:
        version = await intents.changed(version)
        intent = intents.get()
        if (intent.rev, intent.state) != seen:
            seen = intent.rev, intent.state
            emit("intent", rev=intent.rev, goal=intent.goal, text=intent.text, state=intent.state)


async def _follow_activity(scheduler: Scheduler, intents: Slot[Intent], capture) -> None:
    """Full frame rate while the user speaks or a goal is running."""
    active = None
    while True:
        intent = intents.get()
        now = scheduler.goal.active or (intent is not None and intent.state == "SPEAKING")
        if now != active:
            capture.set_active(now)
            active = now
        await asyncio.sleep(0.02)


async def run_agent(
    screen: Screen,
    intents: Slot[Intent],
    snapshots: Slot[Snapshot],
    model,
    opener,
    emit: Callable[..., None],
    scene: str = "",
    config: Config | None = None,
) -> None:
    """Look, listen and act until cancelled."""
    frames = SentFrames()
    executor = Executor(
        intents,
        snapshots,
        screen.elements,
        screen.device,
        screen.takeover,
        frames,
        match_patch=match_patch,
        opener=opener,
        emit=emit,
        pointer=screen.pointer,
        windows=screen.windows,
    )
    scheduler = Scheduler(
        intents,
        snapshots,
        model,
        executor,
        emit=emit,
        scene=scene,
        on_call=frames.add,
        elements=screen.elements,
        config=config or Config(),
    )
    async with asyncio.TaskGroup() as group:
        group.create_task(screen.watcher().run(snapshots))
        group.create_task(scheduler.run())
        group.create_task(_follow_activity(scheduler, intents, screen.capture))


# --- the real desktop ---

DEMO_PORT = 9333
BROWSERS = ("brave-origin", "brave", "chromium")


def launch_demo_browser(url: str, port: int = DEMO_PORT) -> subprocess.Popen:
    """A browser with its own profile, so nothing of the user's is ever on screen in it."""
    browser = next(filter(None, map(shutil.which, BROWSERS)), None)
    if browser is None:
        raise RuntimeError(f"no browser found (tried {', '.join(BROWSERS)})")
    profile = data_dir() / "tmp" / "demo-profile"
    profile.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(
        [browser, f"--user-data-dir={profile}", f"--remote-debugging-port={port}", "--no-first-run", url],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # the launcher is a script: the whole group has to be stopped
    )


def stop_browser(process: subprocess.Popen) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, sig)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=5)
            return


@contextlib.asynccontextmanager
async def real_screen(port: int = DEMO_PORT, on_kill: Callable[[], None] | None = None):
    """Window capture, DevTools elements, virtual pointer and keyboard, takeover watch."""
    from deskpilot.execute.input import TakeoverMonitor, UInputDevice, screen_size
    from deskpilot.observe.capture import ScreenCapture
    from deskpilot.observe.elements_cdp import CdpElements

    size = await screen_size()  # first: an unsupported layout stops before anything is started
    elements, capture = CdpElements(port), ScreenCapture()
    takeover = TakeoverMonitor(on_kill=on_kill)
    device = None
    try:
        takeover.start()
        device = UInputDevice(*size)
        print("Share prompt: pick the DEMO BROWSER window.", file=sys.stderr, flush=True)
        await capture.start()
        proof = WindowProof(capture, elements)
        await capture.next_frame()
        if not await proof.prove():
            raise RuntimeError(
                "the shared window is not the demo browser: nothing may be sent "
                "(if it shows a start page or a dialog, answer it and start again)"
            )
        yield Screen(elements, capture, device, takeover, device, proof)
    finally:
        takeover.close()
        if device:
            device.close()
        await capture.close()
        await elements.close()


def profile_pid(profile: Path) -> int | None:
    """The main process of the browser started with this profile, found by its command line."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        # a browser may rewrite its title into one string with spaces: look at the words, not the entries
        words = b" ".join(argv).split()
        if f"--user-data-dir={profile}".encode() in words and not any(
            w.startswith(b"--type=") for w in words
        ):
            return int(entry.name)
    return None


@contextlib.asynccontextmanager
async def desktop_screen(
    apps: tuple[str, ...],
    port: int = DEMO_PORT,
    on_kill: Callable[[], None] | None = None,
    extra_pids: Callable[[], list[int]] = lambda: [],
):
    """The whole desktop: allowed windows only, one window grabbed at a time, elements by window.

    `extra_pids` are processes this session started besides the ones its opener starts (the demo browser).
    """
    from deskpilot.execute.input import TakeoverMonitor, UInputDevice, screen_size
    from deskpilot.execute.opener import DesktopOpener
    from deskpilot.observe.desktop_watcher import DesktopWatcher
    from deskpilot.observe.elements import DesktopElements
    from deskpilot.observe.elements_cdp import CdpElements
    from deskpilot.observe.window_capture import WindowCapture
    from deskpilot.observe.windows import Policy, WindowTracker

    size = await screen_size()
    browser = CdpElements(port) if "browser" in apps else None
    profile = data_dir() / "tmp" / "demo-profile"

    async def browser_pid() -> int:
        return profile_pid(profile) or -1

    tracker = WindowTracker(Policy(apps=apps))
    elements = DesktopElements(browser, browser_pid)
    takeover, device = TakeoverMonitor(on_kill=on_kill), None
    try:
        takeover.start()
        device = UInputDevice(*size)
        opener = DesktopOpener(tracker, browser.goto if browser else _no_browser)
        inner = opener.own_pids
        tracker.policy.own_pids = lambda: [*inner(), *extra_pids()]
        await tracker.start()
        grabber = WindowCapture(tracker)
        await elements.list()  # warms the accessibility worker before the first goal
        watcher = DesktopWatcher(tracker, grabber, elements)
        yield Screen(
            elements,
            watcher,
            device,
            takeover,
            device,
            source=watcher,
            opener=opener,
            windows=tracker,
            grabber=grabber,
        )
    finally:
        takeover.close()
        if device:
            device.close()
        elements.close()
        if browser:
            await browser.close()


async def _no_browser(url: str) -> None:
    raise ValueError("the browser is not one of the allowed apps")


def _read_stdin(queue: asyncio.Queue) -> None:
    """Lines from stdin without a blocked thread, so the program can always exit."""
    loop, buffer = asyncio.get_running_loop(), bytearray()
    fd = sys.stdin.fileno()

    def ready() -> None:
        chunk = os.read(fd, 4096)
        if not chunk:
            loop.remove_reader(fd)
            queue.put_nowait(None)
            return
        buffer.extend(chunk)
        while b"\n" in buffer:
            line, _, rest = bytes(buffer).partition(b"\n")
            buffer[:] = rest
            queue.put_nowait(line.decode(errors="replace"))

    loop.add_reader(fd, ready)


def instructions(voice: bool, intents: Slot[Intent], emit: Callable[..., None]) -> list[asyncio.Task]:
    """The jobs that fill `intents`; the first one is the source itself."""
    if voice:
        from deskpilot.listen.speech import MicSpeech

        print("Listening. Give it a few seconds to load the speech models.", file=sys.stderr, flush=True)
        return [asyncio.create_task(MicSpeech(emit=emit).run(intents))]  # it traces its own intents
    typed = TypedSpeech()
    _read_stdin(typed.lines)
    print("Ready. Type an instruction.", file=sys.stderr, flush=True)
    return [
        asyncio.create_task(typed.run(intents)),
        asyncio.create_task(trace_intents(intents, emit)),
    ]


async def _until_done(
    agent: asyncio.Task, intents: Slot[Intent], voice: bool, emit: Callable[..., None]
) -> None:
    """Until the typed input ends. A listener or agent that fails stops the program with its error."""
    jobs = [agent]
    try:
        jobs += instructions(voice, intents, emit)
        done, _ = await asyncio.wait(jobs[:2], return_when=asyncio.FIRST_COMPLETED)
        for job in done:
            job.result()
    finally:
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)


async def _main(args: argparse.Namespace) -> None:
    from deskpilot.execute.input import Opener
    from deskpilot.observe.elements_cdp import open_in_front

    apps = tuple(a for a in (args.apps or "").split(",") if a)

    task = asyncio.current_task()
    browser = launch_demo_browser(args.url, args.port) if args.launch_browser else None
    trace = args.trace or data_dir() / "tmp" / "traces" / f"session-{int(time.time())}.jsonl"
    try:
        with Tracer(trace, "session") as tracer:
            model = ModelClient(base_url=args.replay)
            try:
                if browser:
                    await open_in_front(args.port, args.url)
                if apps:
                    own = (lambda: [browser.pid]) if browser else (lambda: [])
                    stage = desktop_screen(apps, args.port, task.cancel, own)
                else:
                    stage = real_screen(args.port, on_kill=task.cancel)
                async with stage as screen:
                    await model.connect()
                    intents = Slot()
                    agent = asyncio.create_task(
                        run_agent(
                            screen,
                            intents,
                            Slot(),
                            model,
                            screen.opener or Opener(screen.elements.goto),
                            tracer.emit,
                        )
                    )
                    await _until_done(agent, intents, args.voice, tracer.emit)
            finally:
                await model.aclose()
    except asyncio.CancelledError:
        print("Stopped.", file=sys.stderr)
    finally:
        if browser:
            stop_browser(browser)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--launch-browser", action="store_true", help="start the demo-profile browser")
    parser.add_argument("--url", default="about:blank", help="page to open with --launch-browser")
    parser.add_argument("--port", type=int, default=DEMO_PORT, help="DevTools port of the demo browser")
    parser.add_argument("--voice", action="store_true", help="listen on the microphone")
    parser.add_argument(
        "--apps",
        help="the whole desktop, limited to these apps (files,calculator,libreoffice,kitty,browser);"
        " without it the demo browser alone is used, as in version 1",
    )
    parser.add_argument("--replay", help="base URL of a replay server instead of the live model")
    parser.add_argument("--trace", type=Path)
    from deskpilot.execute.input import UnsupportedScreen

    try:
        asyncio.run(_main(parser.parse_args()))
    except UnsupportedScreen as error:
        sys.exit(f"deskpilot: {error}")


if __name__ == "__main__":
    main()
