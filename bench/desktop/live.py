"""The live desktop matrix: recorded voice, the real model, real windows. Counts against the daily call limit.

    python -m bench.desktop.live --plan         the plan, its cost and the free calls; nothing is run
    hub lock desktop -- python -m bench.desktop.live OUT      the live runs; the ledger refuses above its cap

Finished runs are kept: starting the same command again does the rest. Commit first: a live run names
its code.
"""

import argparse
import asyncio
import dataclasses
import math
import sys
import time
from pathlib import Path

from bench import live_check, power, runner
from bench.desktop import matrix as plan
from bench.desktop.execute import DesktopRun, baseline_starter, ours_starter
from bench.desktop.rehearse import APPS, browser_window, start_browser, stop_browser
from bench.desktop.stage import NICE_LEVEL, Desktop, Hypr
from bench.matrix import FIRST_WAIT_S, budget, commit, require_mains, stamp
from deskpilot.infer.client import data_dir
from deskpilot.main import DEMO_PORT, desktop_screen

Parts = list[tuple[str, runner.Matrix]]


def remaining(parts: Parts, out: Path) -> list[runner.RunSpec]:
    done = {r["run_id"] for r in runner.read_results(out) if r["status"] != "discarded"}
    return [s for _, matrix in parts for s in runner.plan(matrix) if s.run_id not in done]


def free_calls() -> int:
    ledger = budget()
    return ledger.max_calls_day - ledger.used_today()


def check_budget(spec: runner.RunSpec) -> None:
    need = math.ceil(plan.cost(spec.task)) + 1
    if free_calls() < need:
        raise runner.Unavailable(
            f"the call budget is used up ({free_calls()} free): run it again once earlier calls are a day old"
        )


async def run_live(
    parts: Parts, out: Path, machine: dict, regret_ms: int | None = None, rewarm: bool = False
) -> None:
    hypr = Hypr()
    before = {w.address for w in hypr.clients()}
    start_browser(hypr)
    browser_pid = None
    made: list = []
    images: list = []
    earlier = [0]
    record = data_dir() / "fixtures" / "bench" / out.name
    try:
        browser_pid = await browser_window(hypr, before)
        desktop = Desktop(hypr, data_dir() / "tmp" / "desktop", browser_pids=lambda: {browser_pid})
        own = lambda: [browser_pid, *desktop.started]  # noqa: E731
        async with live_check.heard(True) as ears, desktop_screen(APPS, DEMO_PORT, None, own) as screen:

            def new_model():
                return live_check.Capped(made, limit=10**9, images=images, record_dir=record)

            desktop.warm = screen.elements.list
            model = new_model()
            await model.connect()
            start_b = baseline_starter(
                screen.windows,
                screen.grabber,
                screen.elements,
                screen.device,
                model,
                new_model,
                screen.opener,
            )
            start_o = ours_starter(screen, model, regret_ms=regret_ms)

            def start(system, intents, emit, run):
                return (start_o if system.startswith("ours") else start_b)(system, intents, emit, run)

            run = DesktopRun(desktop, start, voice=ears, rewarm=rewarm)

            async def pace(spec: runner.RunSpec) -> None:
                require_mains()
                check_budget(spec)
                wait = live_check.wait_before_next(
                    images, earlier[0], live_check.IMAGE_GAP_S, time.monotonic()
                )
                await asyncio.sleep(wait if made else FIRST_WAIT_S)

            async def execute(spec, tracer):
                if not power.on_mains():
                    raise runner.Disturbed("begun on battery")
                earlier[0] = len(images)
                print(f"{spec.run_id} {spec.system} {spec.task} take {spec.repeat}", flush=True)
                began = time.monotonic_ns()
                row = await run(spec, tracer)
                if (screen.takeover.last_input_ns() or 0) > began:
                    raise runner.Disturbed("the mouse or keyboard was used during the run")
                if not power.on_mains():
                    raise runner.Disturbed("the charger was unplugged during the run")
                return row

            for _, matrix in parts:
                await runner.run_matrix(out, matrix, execute, pace=pace, stamp=stamp, machine=machine)
            await model.aclose()
    finally:
        stop_browser(browser_pid)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--takes", type=int, help="takes of each task, instead of the plan's")
    parser.add_argument("--tasks", type=lambda s: tuple(s.split(",")), help="only these tasks")
    parser.add_argument("--systems", type=lambda s: tuple(s.split(",")), help="only these systems")
    parser.add_argument("--rewarm", action="store_true", help="warm the listener again before each run")
    parser.add_argument("--regret-ms", type=int, help="wait before a normal command, ours only")
    args = parser.parse_args()
    head = commit(not args.plan)
    parts = plan.matrices("live", head, args.seed)
    if args.takes:
        parts = [(n, dataclasses.replace(m, repeats=args.takes)) for n, m in parts]
    if args.tasks:
        parts = [(n, dataclasses.replace(m, tasks=args.tasks)) for n, m in parts]
    if args.systems:
        parts = [(n, dataclasses.replace(m, systems=args.systems)) for n, m in parts]
    if args.regret_ms is not None:
        note = {"regret_ms": args.regret_ms}
        parts = [(n, dataclasses.replace(m, settings=m.settings | note)) for n, m in parts]
    if args.plan or not args.out:
        runs, calls = plan.estimate(parts)
        print(
            f"{runs} runs, about {calls:.0f} calls; {free_calls()} of {budget().max_calls_day} free in 24 h"
        )
        return
    if not power.on_mains():
        sys.exit(f"Aborted: {power.ON_BATTERY}")
    state = power.measure()
    print(f"Machine: {state.describe()}", flush=True)
    left = remaining(parts, args.out)
    print(f"{len(left)} runs left", flush=True)
    try:
        asyncio.run(
            run_live(
                parts,
                args.out,
                state.fields() | {"app_nice": NICE_LEVEL, "rewarm": args.rewarm},
                args.regret_ms,
                args.rewarm,
            )
        )
    except asyncio.CancelledError:
        print("Stopped by Escape twice.")
    except Exception as error:
        if isinstance(live_check.first_error(error), (runner.Unavailable, live_check.Abort)):
            print(f"Stopped: {live_check.first_error(error)}")
        else:
            sys.exit(live_check.report_crash(error, args.out))
    finished = len(runner.plan(parts[0][1])) - len(remaining(parts, args.out))
    print(f"{finished} runs finished. Results in {args.out}")


if __name__ == "__main__":
    main()
