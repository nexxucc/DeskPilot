"""Start, or take up again, a benchmark matrix.

    python -m bench.matrix OUT --day 1 --plan       what is left and what it would cost, nothing is run
    python -m bench.matrix OUT --day 1 --live       real desktop, live model (run it under the desktop lock)
    python -m bench.matrix OUT --day 1 --rehearse   headless with a stand-in model: a wiring check only
    python -m bench.matrix OUT --day 1 --replay DIR headless, answers and model timing from recordings
    python -m bench.matrix OUT --tonight --live     the two parts of pacing.md, A first, in OUT/part-a and -b

Day 1 is the four single-action tasks, five takes each; day 2 the other tasks, three takes (pacing.md).
The same command takes a matrix up where it stopped: at the call budget, at a lost window or listener, or
on Escape pressed twice. Instructions are our recorded clips, unless `--scripted` is given.

Before the start, and before every run, the power source, the CPU clock and the time to decode a fixed
clip are noted. Live runs need mains power, and a matrix is not taken up on a machine that decodes more
than 25 % faster or slower than at its first start.
"""

import argparse
import asyncio
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from bench import baseline, headless, live_check, power, runner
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
# the one-evening plan of pacing.md, fixed before any live run: (part, tasks, systems, takes)
TONIGHT = (("A", SINGLE, SYSTEMS, 3), ("B", ("moved", "covered", "cancelled"), (OURS, "B1"), 2))
Parts = list[tuple[Path, runner.Matrix]]
EXPECTED_CALLS = {True: 1.25, False: 2.0}  # by whether the task takes a single action
CALLS_TO_START = {True: 2, False: 3}  # a run is not begun with fewer left in the budget
FIRST_WAIT_S = 60.0  # whatever ran just before has had the per-minute limit to itself


def budget() -> Ledger:
    return Ledger(data_dir() / "api-ledger.jsonl")


def remaining(parts: Parts) -> list[runner.RunSpec]:
    """The runs not yet finished, in the order they will be done."""
    left = []
    for out, matrix in parts:
        finished = {r["run_id"] for r in runner.read_results(out) if r["status"] != "discarded"}
        left += [s for s in runner.plan(matrix) if s.run_id not in finished]
    return left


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


def check_resume(out: Path, state: power.State) -> None:
    """Times from a machine that has become much faster or slower do not belong in the same table."""
    path = out / "manifest.json"
    first = json.loads(path.read_text()).get("machine") if path.exists() else None
    if first and abs(state.decode_ms / first["decode_ms"] - 1) > power.MAX_DRIFT:
        raise ValueError(
            f"a decode takes {state.decode_ms} ms now and took {first['decode_ms']} ms at the first start of"
            f" {out}: more than {power.MAX_DRIFT:.0%} apart. Then: {first}. Now: {state.fields()}"
        )


async def stamp() -> dict:
    return (await asyncio.to_thread(power.measure)).fields()


def require_mains() -> None:
    if not power.on_mains():
        raise runner.Unavailable(power.ON_BATTERY)


def settings(args) -> dict:
    by_name = {s.name: asdict(s) for s in baseline.SYSTEMS}
    by_name[OURS] = asdict(agent_config(measuring=True))
    every = {
        "systems": {name: by_name[name] for name in args.systems},
        "voice": not args.scripted,
        "stand_in": args.rehearse,
        "image_gap_s": live_check.IMAGE_GAP_S if args.live else 0,
    }
    if args.part:
        every["part"] = args.part
    return json.loads(json.dumps(every, default=str))


async def run_live(parts: Parts, name: str, voice: bool, machine: dict) -> None:
    record = data_dir() / "fixtures" / "bench" / name
    await live_check.Capped([]).aclose()  # fails now, not later, if there is no API key
    ledger, task = budget(), asyncio.current_task()
    left = remaining(parts)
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
                require_mains()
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
                if not power.on_mains():
                    raise runner.Disturbed("begun on battery")
                earlier[0] = len(images)
                print(f"{spec.run_id} {spec.system} {spec.task} take {spec.repeat}", flush=True)
                began = time.monotonic_ns()
                page = await run(spec, tracer)
                # the same rule for every system, whether or not it watches for the user itself
                if (stage.screen.takeover.last_input_ns() or 0) > began:
                    raise runner.Disturbed("the mouse or keyboard was used during the run")
                if not power.on_mains():
                    raise runner.Disturbed("the charger was unplugged during the run")
                return page

            for out, matrix in parts:
                await runner.run_matrix(out, matrix, execute, pace=pace, stamp=stamp, machine=machine)
    finally:
        scenes.stop()


async def run_headless(parts: Parts, voice: bool, recordings: Path | None, machine: dict | None) -> None:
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

            for out, matrix in parts:
                await runner.run_matrix(out, matrix, execute, stamp=stamp if voice else None, machine=machine)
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
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--day", type=int, choices=DAYS, help="tasks and takes of pacing.md")
    which.add_argument("--tonight", action="store_true", help="parts A and B of pacing.md")
    parser.add_argument("--tasks", type=lambda s: tuple(s.split(",")))
    parser.add_argument("--systems", type=lambda s: tuple(s.split(",")), default=SYSTEMS)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--scripted", action="store_true", help="no voice: wiring checks only")
    args = parser.parse_args(argv)
    args.part = None
    if args.tonight and (args.tasks or args.repeats or args.systems != SYSTEMS):
        parser.error("--tonight is fixed: give no --tasks, --systems or --repeats")
    if args.day:
        named, repeats = DAYS[args.day]
        args.tasks, args.repeats = args.tasks or named, args.repeats or repeats
    if not args.tonight and (not args.tasks or not args.repeats):
        parser.error("give --day, --tonight, or both --tasks and --repeats")
    if unknown := set(args.tasks or ()) - set(tasks.TASKS):
        parser.error(f"unknown tasks: {sorted(unknown)}")
    if unknown := set(args.systems) - {OURS} - {s.name for s in baseline.SYSTEMS}:
        parser.error(f"unknown systems: {sorted(unknown)}")
    if args.live and args.scripted:
        parser.error("live runs hear the recorded clips: scripted speech gives no latency")
    return args


def build(args) -> Parts:
    """One matrix, or one for each part of tonight's plan, each with a directory and manifest of its own."""
    live = args.live or args.plan
    mode = "live" if live else "replay"
    head = commit(args.live)
    wanted = TONIGHT if args.tonight else ((None, args.tasks, args.systems, args.repeats),)
    parts = []
    for part, named, systems, repeats in wanted:
        given = argparse.Namespace(**{**vars(args), "live": live, "part": part, "systems": systems})
        matrix = runner.Matrix(mode, systems, named, repeats, args.seed, head, settings(given))
        parts.append((args.out / f"part-{part.lower()}" if part else args.out, matrix))
    return parts


def main() -> None:
    args = parse()
    parts = build(args)
    ledger = budget()
    if args.live or args.plan:
        print(summary(remaining(parts), ledger.used_today(), ledger.max_calls_day))
    if args.plan:
        return
    machine = None
    if args.live and not power.on_mains():
        sys.exit(f"Aborted: {power.ON_BATTERY}. A live benchmark is not run on battery")
    if not args.scripted:  # with no voice there is no decoding to time
        state = power.measure()
        print(f"Machine: {state.describe()}", flush=True)
        try:
            for out, _ in parts:
                check_resume(out, state)
        except ValueError as error:
            sys.exit(f"Aborted: {error}")
        machine = state.fields()
    try:
        if args.live:
            asyncio.run(run_live(parts, args.out.name, not args.scripted, machine))
        else:
            asyncio.run(run_headless(parts, not args.scripted, args.replay, machine))
    except asyncio.CancelledError:
        print("Stopped by Escape twice.")
    except ValueError as error:
        sys.exit(f"Aborted: {error}")
    except Exception as error:
        if isinstance(live_check.first_error(error), (runner.Unavailable, live_check.Abort)):
            print(f"Stopped: {live_check.first_error(error)}")
        else:
            sys.exit(live_check.report_crash(error, args.out))
    total = sum(len(runner.plan(matrix)) for _, matrix in parts)
    print(f"{total - len(remaining(parts))} of {total} runs finished. Results in {args.out}")


if __name__ == "__main__":
    main()
