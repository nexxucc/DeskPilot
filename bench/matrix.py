"""Start, or take up again, a benchmark matrix.

    python -m bench.matrix OUT --day 1 --plan       what is left and what it would cost, nothing is run
    python -m bench.matrix OUT --day 1 --live       real desktop, live model (run it under the desktop lock)
    python -m bench.matrix OUT --day 1 --rehearse   headless with a stand-in model: a wiring check only
    python -m bench.matrix OUT --day 1 --replay DIR headless, answers and model timing from recordings

Day 1 is the four single-action tasks, five takes each; day 2 the other tasks, three takes (pacing.md).
The same command takes a matrix up where it stopped: at the call budget, at a lost window or listener, or
on Escape pressed twice. Instructions are our recorded clips, unless `--scripted` is given.
"""

import argparse
import asyncio
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from bench import baseline, headless, live_check, runner
from bench.execute import OURS, Run, agent_config
from bench.oracle import Oracle
from bench.replay import ReplayServer, build_delays, load_recordings
from bench.scenes import tasks
from bench.scenes.server import SceneServer
from deskpilot.infer.client import data_dir
from deskpilot.infer.ledger import Ledger

SYSTEMS = (OURS, "B0", "B1")
SINGLE = tuple(name for name, task in tasks.TASKS.items() if task.kind == "single")
DAYS = {1: (SINGLE, 5), 2: (tuple(t for t in tasks.TASKS if t not in SINGLE), 3)}
EXPECTED_CALLS = {True: 1.25, False: 2.0}  # by whether the task takes a single action
CALLS_TO_START = {True: 2, False: 3}  # a run is not begun with fewer left in the budget
FIRST_WAIT_S = 60.0  # whatever ran just before has had the per-minute limit to itself


def budget() -> Ledger:
    return Ledger(data_dir() / "api-ledger.jsonl")


def remaining(matrix: runner.Matrix, out: Path) -> list[runner.RunSpec]:
    finished = {r["run_id"] for r in runner.read_results(out) if r["status"] != "discarded"}
    return [s for s in runner.plan(matrix) if s.run_id not in finished]


def summary(left: list[runner.RunSpec], used: int, limit: int) -> str:
    expected = sum(EXPECTED_CALLS[s.task in SINGLE] for s in left)
    return (
        f"{len(left)} runs left, about {expected:.0f} calls; {max(0, limit - used)} of {limit} calls are"
        f" free in the last 24 h"
    )


def check_budget(spec: runner.RunSpec, ledger: Ledger) -> None:
    free = ledger.max_calls_day - ledger.used_today()
    if free < CALLS_TO_START[spec.task in SINGLE]:
        raise runner.Unavailable(
            f"the call budget is used up ({free} of {ledger.max_calls_day} free): "
            "run the same command again once earlier calls are a day old"
        )


def commit(live: bool) -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ("git", "-C", str(live_check.ROOT), *args), capture_output=True, text=True, check=True
        ).stdout.strip()

    head = git("rev-parse", "--short", "HEAD")
    if not git("status", "--porcelain", "--untracked-files=no"):
        return head
    if live:
        sys.exit("Aborted: commit first, live runs have to name the code that made them")
    return f"{head}+uncommitted"


def settings(args) -> dict:
    by_name = {s.name: asdict(s) for s in baseline.SYSTEMS}
    by_name[OURS] = asdict(agent_config(measuring=True))
    every = {
        "systems": {name: by_name[name] for name in args.systems},
        "voice": not args.scripted,
        "stand_in": args.rehearse,
        "image_gap_s": live_check.IMAGE_GAP_S if args.live else 0,
    }
    return json.loads(json.dumps(every, default=str))


async def run_live(out: Path, matrix: runner.Matrix, voice: bool) -> None:
    record = data_dir() / "fixtures" / "bench" / out.name
    await live_check.Capped([]).aclose()  # fails now, not later, if there is no API key
    ledger, task = budget(), asyncio.current_task()
    left = remaining(matrix, out)
    if not left:
        return
    check_budget(left[0], ledger)  # before the user is asked for anything
    made: list = []
    images: list = []
    earlier = [0]
    scenes = SceneServer().start()
    try:
        async with (
            live_check.heard(voice) as ears,
            live_check.shared_browser(scenes, task.cancel) as stage,
        ):
            client = lambda: live_check.Capped(  # noqa: E731
                made, limit=10**9, images=images, record_dir=record
            )
            run = Run(stage, scenes, client=client, voice=ears)

            async def pace(spec: runner.RunSpec) -> None:
                check_budget(spec, ledger)
                wait = live_check.wait_before_next(
                    images, earlier[0], live_check.IMAGE_GAP_S, time.monotonic()
                )
                await asyncio.sleep(wait if made else FIRST_WAIT_S)

            async def execute(spec, tracer):
                try:
                    await live_check.require_front(stage)
                except live_check.Abort as error:
                    raise runner.Unavailable(str(error)) from error
                earlier[0] = len(images)
                print(f"{spec.run_id} {spec.system} {spec.task} take {spec.repeat}", flush=True)
                began = time.monotonic_ns()
                page = await run(spec, tracer)
                # the same rule for every system, whether or not it watches for the user itself
                if (stage.screen.takeover.last_input_ns() or 0) > began:
                    raise runner.Disturbed("the mouse or keyboard was used during the run")
                return page

            await runner.run_matrix(out, matrix, execute, pace=pace)
    finally:
        scenes.stop()


async def run_headless(out: Path, matrix: runner.Matrix, voice: bool, recordings: Path | None) -> None:
    """With `recordings` they answer; without, a stand-in does and the runs only check the wiring."""
    scenes, oracle = SceneServer().start(), None
    if recordings:
        found = load_recordings(recordings)
        replay = ReplayServer(found, build_delays(found))
    else:
        oracle = Oracle()
        replay = ReplayServer({}, live_check.REHEARSAL_DELAYS, allow_synthetic=True, answer=oracle)
    replay.start()
    try:
        async with headless.headless_stage() as stage, live_check.heard(voice) as ears:
            run = Run(stage, scenes, replay, oracle, voice=ears)

            async def execute(spec, tracer):
                page = await run(spec, tracer)
                if recordings:
                    return page
                return runner.PageData(page.events, page.offset_start_ns, page.offset_end_ns)

            await runner.run_matrix(out, matrix, execute)
    finally:
        replay.stop()
        scenes.stop()


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="where the results go; give it again to go on")
    how = parser.add_mutually_exclusive_group(required=True)
    how.add_argument("--plan", action="store_true", help="only say what is left and what it costs")
    how.add_argument("--live", action="store_true")
    how.add_argument("--rehearse", action="store_true")
    how.add_argument("--replay", type=Path, metavar="RECORDINGS")
    parser.add_argument("--day", type=int, choices=DAYS, help="tasks and takes of pacing.md")
    parser.add_argument("--tasks", type=lambda s: tuple(s.split(",")))
    parser.add_argument("--systems", type=lambda s: tuple(s.split(",")), default=SYSTEMS)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--scripted", action="store_true", help="no voice: wiring checks only")
    args = parser.parse_args(argv)
    if args.day:
        named, repeats = DAYS[args.day]
        args.tasks, args.repeats = args.tasks or named, args.repeats or repeats
    if not args.tasks or not args.repeats:
        parser.error("give --day, or both --tasks and --repeats")
    if unknown := set(args.tasks) - set(tasks.TASKS):
        parser.error(f"unknown tasks: {sorted(unknown)}")
    if unknown := set(args.systems) - {OURS} - {s.name for s in baseline.SYSTEMS}:
        parser.error(f"unknown systems: {sorted(unknown)}")
    if args.live and args.scripted:
        parser.error("live runs hear the recorded clips: scripted speech gives no latency")
    return args


def main() -> None:
    args = parse()
    live = args.live or args.plan
    mode = "live" if live else "replay"
    matrix = runner.Matrix(
        mode,
        args.systems,
        args.tasks,
        args.repeats,
        args.seed,
        commit(args.live),
        settings(argparse.Namespace(**{**vars(args), "live": live})),
    )
    ledger = budget()
    if live:
        print(summary(remaining(matrix, args.out), ledger.used_today(), ledger.max_calls_day))
    if args.plan:
        return
    try:
        if args.live:
            asyncio.run(run_live(args.out, matrix, not args.scripted))
        else:
            asyncio.run(run_headless(args.out, matrix, not args.scripted, args.replay))
    except asyncio.CancelledError:
        print("Stopped by Escape twice.")
    except ValueError as error:
        sys.exit(f"Aborted: {error}")
    except Exception as error:
        if isinstance(live_check.first_error(error), (runner.Unavailable, live_check.Abort)):
            print(f"Stopped: {live_check.first_error(error)}")
        else:
            sys.exit(live_check.report_crash(error, args.out))
    done = len(runner.plan(matrix)) - len(remaining(matrix, args.out))
    print(f"{done} of {len(runner.plan(matrix))} runs finished. Results in {args.out}")


if __name__ == "__main__":
    main()
