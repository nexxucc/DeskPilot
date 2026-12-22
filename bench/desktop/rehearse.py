"""Rehearsal of the desktop matrix with the stand-in model: wiring only, no model quality, no latency claim.

    hub lock desktop -- uv run python -m bench.desktop.rehearse [--tasks a,b] [--systems ours,B0] [--takes 1]

Starts the demo browser and the apps in workspace 9, runs every chosen task, closes what it started.
"""

import argparse
import asyncio
import contextlib
import os
import shutil
import signal
import time
from pathlib import Path

from bench import live_check, runner
from bench.desktop import matrix as plan
from bench.desktop.execute import DesktopRun, baseline_starter, ours_starter
from bench.desktop.oracle import DesktopOracle
from bench.desktop.stage import Desktop, Hypr
from bench.desktop.tasks import TASKS
from bench.live_check import REHEARSAL_DELAYS
from bench.replay import ReplayServer
from deskpilot.infer.client import ModelClient, data_dir
from deskpilot.main import BROWSERS, DEMO_PORT, desktop_screen

APPS = ("files", "calculator", "libreoffice", "kitty", "browser")


def start_browser(hypr: Hypr) -> None:
    program = next(filter(None, map(shutil.which, BROWSERS)))
    profile = data_dir() / "tmp" / "demo-profile"
    profile.mkdir(parents=True, exist_ok=True)
    hypr.exec(
        f"{program} --user-data-dir={profile} --remote-debugging-port={DEMO_PORT} --no-first-run about:blank"
    )


def stop_browser(pid: int | None) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not pid or not Path(f"/proc/{pid}").exists():
            return
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, sig)
        time.sleep(3)


async def browser_window(hypr: Hypr, before: set[str]) -> int:
    """The pid of the window the demo browser opened: the launcher's own pid is not the window's."""
    for _ in range(150):
        new = [w for w in hypr.clients() if w.address not in before and w.cls.startswith("brave")]
        if new:
            return new[0].pid
        await asyncio.sleep(0.2)
    raise TimeoutError("the demo browser did not appear")


async def rehearse(
    tasks: tuple[str, ...], systems: tuple[str, ...], takes: int, out: Path, voice: bool = False
) -> list[dict]:
    hypr = Hypr()
    oracle = DesktopOracle()
    replay = ReplayServer({}, REHEARSAL_DELAYS, allow_synthetic=True, answer=oracle).start()
    before = {w.address for w in hypr.clients()}
    browser_pid = None
    start_browser(hypr)
    try:
        browser_pid = await browser_window(hypr, before)
        desktop = Desktop(hypr, data_dir() / "tmp" / "desktop", browser_pids=lambda: {browser_pid})
        oracle.screen = desktop.sees
        own = lambda: [browser_pid, *desktop.started]  # noqa: E731
        async with live_check.heard(voice) as ears, desktop_screen(APPS, DEMO_PORT, None, own) as screen:
            desktop.warm = screen.elements.list
            model = ModelClient(base_url=replay.base_url)
            await model.connect()

            def new_model():
                return ModelClient(base_url=replay.base_url)

            start_b = baseline_starter(
                screen.windows,
                screen.grabber,
                screen.elements,
                screen.device,
                model,
                new_model,
                screen.opener,
            )
            start_o = ours_starter(screen, model)

            def start(system, intents, emit, run):
                return (start_o if system.startswith("ours") else start_b)(system, intents, emit, run)

            execute = DesktopRun(desktop, start, voice=ears)
            matrix = runner.Matrix(
                "replay",
                systems,
                tasks,
                takes,
                1,
                "rehearsal",
                {**plan.settings("rehearsal", systems), "stand_in": True},
            )
            rows = await runner.run_matrix(out, matrix, execute)
            await model.aclose()
            return rows
    finally:
        replay.stop()
        for reason in oracle.errors:
            print("stand-in:", reason[:300])
        stop_browser(browser_pid)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--systems", default=",".join(plan.LIVE_SYSTEMS))
    parser.add_argument("--takes", type=int, default=1)
    default_out = data_dir() / "tmp" / "desktop" / f"rehearsal-{int(time.time())}"
    parser.add_argument("--out", default=str(default_out))
    parser.add_argument("--voice", action="store_true", help="play the user's clips into the real listener")
    args = parser.parse_args()
    rows = asyncio.run(
        rehearse(
            tuple(args.tasks.split(",")),
            tuple(args.systems.split(",")),
            args.takes,
            Path(args.out),
            args.voice,
        )
    )
    for row in rows:
        print(row.get("task"), row.get("system"), row.get("success"), row.get("wrong"), row.get("extra"))


if __name__ == "__main__":
    main()
