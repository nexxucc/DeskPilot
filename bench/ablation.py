"""What each step saves, on replay: B0 -> B1 -> B1-fast -> ours without the early start -> ours.

    python -m bench.ablation OUT --replay data/fixtures     run (or take up again) and print the tables
    python -m bench.ablation OUT --report                   print the tables of a finished run

B1-fast is B1 with the shorter end-of-speech wait, so that saving is not counted as one of ours.

Every system hears the same recorded clips and is answered from the same live recordings, with first
token times drawn from measured live calls: the draw depends on the page, the step, the words and how
often they were asked, not on the system. Tasks without a recorded answer are left out and named.
An instruction heard differently from every recording gets no answer; those calls are counted.

A recorded answer names elements by the ids of the page it was given for. Before it is replayed each id
is moved to the same element of this page: the one of that name if the instruction says the name,
otherwise the one of that role at the same place in the list ("the first result" has another title on
every page). An answer that names an element but was saved without its element list is not used.
"""

import argparse
import asyncio
import contextlib
import json
import re
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np

from bench import execute, headless, live_check, matrix, report, runner
from bench.replay import Recording, ReplayServer, _Handler, build_delays, load_recordings
from bench.scenes import tasks
from bench.scenes.server import SceneServer
from deskpilot.trace import read_trace

NO_EARLY = "ours-no-early"
LADDER = ("B0", "B1", "B1-fast", NO_EARLY, execute.OURS)
_LINE = re.compile(r'^([ea]\d+) (\S+) "(.*)" -?\d+,', re.MULTILINE)
_NAMED = re.compile(r"\be\d+\b")


@contextlib.contextmanager
def variant(system: str):
    """The name the runner knows the system by, with our agent's settings changed for this variant."""
    if system != NO_EARLY:
        yield system
        return
    before = dict(execute.MEASURING)
    execute.MEASURING["early_start"] = False
    try:
        yield execute.OURS
    finally:
        execute.MEASURING.clear()
        execute.MEASURING.update(before)


def text_of(data: str) -> str:
    if data == "[DONE]":
        return ""
    return "".join((c.get("delta") or {}).get("content") or "" for c in json.loads(data).get("choices") or [])


def commands(answer: str) -> str:
    """The answer without what it types: only there does "e6" mean an element."""
    return "\n".join(line.split('"')[0] for line in answer.splitlines())


def move_ids(answer: str, recorded: str, current: str, instruction: str) -> str:
    """`answer`, given for the element list `recorded`, naming the elements of the list `current`."""
    then = {i: (role, name) for i, role, name in _LINE.findall(recorded)}
    now = [(i, role, name) for i, role, name in _LINE.findall(current)]

    def same(found: re.Match) -> str:
        if found[0] not in then:
            return found[0]
        role, name = then[found[0]]
        if name and f" {name.lower()} " in f" {instruction} ":
            matches = [i for i, r, n in now if (r, n) == (role, name)]
        else:
            place = [i for i, (r, _) in then.items() if r == role].index(found[0])
            matches = [i for i, r, _ in now if r == role][place : place + 1]
        return matches[0] if len(matches) == 1 else "e0"  # no such element: the command is refused

    lines = []
    for line in answer.split("\n"):
        head, quote, typed = line.partition('"')
        lines.append(_NAMED.sub(same, head) + quote + typed)
    return "\n".join(lines)


def moved(rec: Recording, recorded: str, current: str, instruction: str) -> Recording:
    """The recording with its ids moved, in as many events so that the replayed timing is the same."""
    answer = "".join(text_of(data) for _, data in rec.events)
    new = move_ids(answer, recorded, current, instruction)
    if new == answer:
        return rec
    carrying = [i for i, (_, data) in enumerate(rec.events) if text_of(data)]
    events = list(rec.events)
    for n, i in enumerate(carrying):
        start, end = (len(new) * n // len(carrying), len(new) * (n + 1) // len(carrying))
        chunk = json.loads(events[i][1])
        chunk["choices"][0]["delta"]["content"] = new[start:end]
        events[i] = (events[i][0], json.dumps(chunk))
    return replace(rec, events=tuple(events))


def element_lists(recordings: dict) -> tuple[dict, dict[str, str]]:
    """The recordings that can be replayed on another page, and the element list of each by its file."""
    usable, lists = {}, {}
    for key, group in recordings.items():
        for rec in group:
            context = json.loads(Path(rec.path).read_text()).get("context", "")
            if context:
                lists[rec.path] = context
            elif _NAMED.search(commands("".join(text_of(data) for _, data in rec.events))):
                continue
            usable.setdefault(key, []).append(rec)
    return usable, lists


class _Asking(_Handler):
    def _body(self) -> bytes:
        body = super()._body()
        content = json.loads(body)["messages"][-1]["content"]
        self.server.asking.text = "\n".join(p.get("text", "") for p in content)
        return body


class MovedIds(ReplayServer):
    """Replays each answer with the ids of the page the request was made from."""

    def __init__(self, recordings: dict, delays: dict, lists: dict[str, str], **kwargs) -> None:
        super().__init__(recordings, delays, **kwargs)
        self.RequestHandlerClass = _Asking
        self.lists, self.asking = lists, threading.local()

    def take(self, key):
        rec, n = super().take(key)
        if rec is not None and rec.path in self.lists:
            rec = moved(rec, self.lists[rec.path], self.asking.text, key[2])
        return rec, n


def recorded_tasks(recordings: dict) -> tuple[str, ...]:
    scenes = {scene for scene, step, _ in recordings if step == 0}
    return tuple(name for name in tasks.TASKS if name in scenes)


async def run(out: Path, plan: runner.Matrix, recordings: dict) -> None:
    usable, lists = element_lists(recordings)
    replay = MovedIds(usable, build_delays(recordings), lists).start()
    scenes = SceneServer().start()
    try:
        async with headless.headless_stage() as stage, live_check.heard(True) as ears:
            one = execute.Run(stage, scenes, replay, voice=ears)

            async def each(spec, tracer):
                try:
                    with variant(spec.system) as system:
                        return await one(replace(spec, system=system), tracer)
                finally:  # a run that failed for want of a recording is counted too
                    asked = {
                        "run_id": spec.run_id,
                        "calls": len(replay.log),
                        "unanswered": sum(c["status"] != 200 for c in replay.log),
                    }
                    with (out / "calls.jsonl").open("a") as f:
                        f.write(json.dumps(asked) + "\n")
                    print(f"{spec.run_id} {spec.system} {spec.task} take {spec.repeat}", flush=True)

            await runner.run_matrix(out, plan, each)
    finally:
        replay.stop()
        scenes.stop()


def paired(rows: list[dict], before: str, after: str) -> list[tuple[str, float]]:
    """(task, ms saved) for every take both systems did successfully."""
    times = {
        (r["system"], r["task"], r["repeat"]): r["latency_ms"]
        for r in rows
        if r["status"] == "ok" and r["outcome"] == "success" and r["latency_ms"] is not None
    }
    return [
        (task, ms - times[after, task, repeat])
        for (system, task, repeat), ms in times.items()
        if system == before and (after, task, repeat) in times
    ]


def savings(rows: list[dict]) -> str:
    names = sorted({r["task"] for r in rows})
    header = ["step", "pairs", "saved p50 ms [95%]", *names]
    table = []
    for before, after in zip(LADDER, LADDER[1:], strict=False):
        pairs = paired(rows, before, after)
        cells = [f"{before} -> {after}", str(len(pairs)), "-"]
        if pairs:
            mid, low, high = report.bootstrap([ms for _, ms in pairs], np.median)
            cells[2] = f"{mid:.0f} [{low:.0f}, {high:.0f}]"
        for name in names:
            own = [ms for task, ms in pairs if task == name]
            cells.append(f"{np.median(own):.0f}" if own else "-")
        table.append(cells)
    return report._table(header, table)


def stages(rows: list[dict]) -> str:
    """Median ms per stage for each system and task, successful runs."""
    table = []
    for task in sorted({r["task"] for r in rows}):
        for system in LADDER:
            split = [
                s
                for r in rows
                if (r["system"], r["task"]) == (system, task)
                and r.get("outcome") == "success"
                and r["trace"].exists()
                and (s := report.segments(read_trace(r["trace"])))
            ]
            medians = [f"{np.median([s[n] for s in split]):.0f}" if split else "-" for n in report.SEGMENTS]
            table.append([task, system, str(len(split)), *medians])
    return report._table(["task", "system", "n", *report.SEGMENTS], table)


def tables(out: Path) -> str:
    rows = report.load([out])
    calls = {}
    if (out / "calls.jsonl").exists():
        for line in (out / "calls.jsonl").read_text().splitlines():
            entry = json.loads(line)
            calls[entry["run_id"]] = entry
    asked = []
    for system in LADDER:
        own = [calls[r["run_id"]] for r in rows if r["system"] == system and r["run_id"] in calls]
        asked.append(
            [system, str(sum(c["calls"] for c in own)), str(sum(c["unanswered"] for c in own)), str(len(own))]
        )
    return "\n\n".join(
        [
            report.report(rows),
            "What each step saves (same task and take, both successful; positive = faster):",
            savings(rows),
            "Median ms per stage, by task:",
            stages(rows),
            report._table(["system", "calls", "without a recording", "runs"], asked),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    how = parser.add_mutually_exclusive_group(required=True)
    how.add_argument("--replay", type=Path, metavar="RECORDINGS")
    how.add_argument("--report", action="store_true")
    parser.add_argument("--tasks", type=lambda s: tuple(s.split(",")))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.replay:
        recordings = load_recordings(args.replay)
        usable = element_lists(recordings)[0]
        chosen = args.tasks or recorded_tasks(usable)
        left_out = [t for t in tasks.TASKS if t not in chosen]
        unused = sum(map(len, recordings.values())) - sum(map(len, usable.values()))
        print(f"tasks: {', '.join(chosen)}; left out: {', '.join(left_out) or 'none'}", flush=True)
        print(f"recordings without an element list, not used: {unused}", flush=True)
        by_name = {s.name: s for s in execute.baseline.SYSTEMS}
        settings = {"systems": {n: repr(by_name.get(n, n)) for n in LADDER}, "voice": True}
        plan = runner.Matrix(
            "replay", LADDER, chosen, args.repeats, args.seed, matrix.commit(False), settings
        )
        args.out.mkdir(parents=True, exist_ok=True)
        asyncio.run(run(args.out, plan, recordings))
    print(tables(args.out))


if __name__ == "__main__":
    main()
