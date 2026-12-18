"""Run every (system, task, repeat) in an interleaved order and record what happened.

Output directory: `manifest.json`, one trace per run in `traces/`, one line per finished run in
`results.jsonl`. Running again with the same settings resumes; different settings or code are refused.

How one run is carried out (page, audio, system under test) is the `execute` argument.
"""

import json
import random
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from bench import baseline, clock
from bench.scenes import tasks
from deskpilot.trace import Tracer, read_trace

MODES = ("live", "replay")
INPUT_EVENTS = (
    "click",
    "dblclick",
    "contextmenu",
    "auxclick",
    "scroll",
    "key",
    "input",
    "change",
    "submit",
    "dismissed",
)


REPLAY_ONLY = {s.name for s in baseline.SYSTEMS if s.replay_only}


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    system: str
    task: str
    repeat: int
    scene_seed: int  # same for every system, so they face the same page and replayed answers


@dataclass(frozen=True)
class Matrix:
    mode: str
    systems: tuple[str, ...]
    tasks: tuple[str, ...]
    repeats: int
    seed: int
    commit: str
    settings: dict = field(default_factory=dict)  # every setting of every system, for the record


@dataclass(frozen=True)
class PageData:
    events: list[dict]
    offset_start_ns: int
    offset_end_ns: int
    synthetic: bool = False  # a hand-written model answer was served


class Unavailable(Exception):
    """The harness could not do the run (browser gone, call budget spent). Not a result."""


Execute = Callable[[RunSpec, Tracer], Awaitable[PageData]]


def plan(matrix: Matrix) -> list[RunSpec]:
    """Each repeat visits the tasks in a new order, and each task the systems in a new order."""
    rng = random.Random(f"order|{matrix.seed}")
    specs: list[RunSpec] = []
    for repeat in range(matrix.repeats):
        for task in rng.sample(matrix.tasks, len(matrix.tasks)):
            scene_seed = random.Random(f"{matrix.seed}|{task}|{repeat}").randrange(1_000_000)
            for system in rng.sample(matrix.systems, len(matrix.systems)):
                specs.append(RunSpec(f"r{len(specs):05d}", system, task, repeat, scene_seed))
    return specs


def read_results(out_dir: str | Path) -> list[dict]:
    path = Path(out_dir) / "results.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line cut off by an interruption: that run is simply done again
    return rows


def _words(text: str) -> list[str]:
    return "".join(c for c in text.lower() if c.isalnum() or c.isspace()).split()


def cut_short(trace: list[dict], sentences: tuple[str, ...]) -> bool | None:
    """Was anything done for only the beginning of a spoken sentence? None if the trace cannot tell."""
    heard = {e["rev"]: _words(e["text"]) for e in trace if e["ev"] == "intent" and "text" in e}
    if not heard:
        return None
    asked = {e.get("gen"): e.get("rev") for e in trace if e["ev"] == "call_start"}
    spoken = [_words(s) for s in sentences]
    found = False
    for action in (e for e in trace if e["ev"] == "action"):
        words = heard.get(action.get("rev", asked.get(action.get("gen"))))
        if words is None:
            return None
        partial = any(len(words) < len(s) and s[: len(words)] == words for s in spoken)
        found = found or (partial and words not in spoken)
    return found


def evaluate(spec: RunSpec, page: PageData, trace_path: Path, tracer: Tracer) -> dict:
    """Add the page's events to the trace and judge the run."""
    if page.synthetic:
        return {"status": "synthetic"}
    verdict = tasks.score(spec.task, spec.scene_seed, page.events)

    def to_ns(t_ms: float) -> int:
        return clock.to_monotonic_ns(t_ms, page.offset_start_ns, page.offset_end_ns)

    try:
        correct_ns = None if verdict["correct_t_ms"] is None else to_ns(verdict["correct_t_ms"])
        for event in page.events:
            if event["type"] in INPUT_EVENTS:
                correct = event["t_ms"] == verdict["correct_t_ms"] or None
                tracer.emit(
                    "effect", t_ns=to_ns(event["t_ms"]), type=event["type"], k=event.get("k"), correct=correct
                )
    except ValueError as error:
        return {"status": "discarded", "reason": str(error)}
    tracer.flush()
    trace = read_trace(trace_path)
    truth = [e["t_ns"] for e in trace if e["ev"] == "speech_end_truth"]
    if not truth:
        return {"status": "discarded", "reason": "no speech_end_truth in the trace"}
    calls = [e for e in trace if e["ev"] == "call_start"]
    first_action = next((e["t_ns"] for e in trace if e["ev"] == "action"), None)
    return {
        "status": "ok",
        "outcome": tasks.outcome(verdict, trace),
        "latency_ms": None if correct_ns is None else (correct_ns - truth[-1]) / 1e6,
        "reflex": any(
            e.get("trigger") == "reflex" and (first_action is None or e["t_ns"] <= first_action)
            for e in trace
        ),
        "wrong": len(verdict["wrong"]),
        "missed_click": len(verdict["missed_click"]),
        "mutated": verdict["mutated"],
        "cut_short": cut_short(trace, tasks.TASKS[spec.task].utterances),
        "calls": len(calls),
        "first_call_mode": calls[0].get("mode") if calls else None,
        "tokens": sum((e.get("usage") or {}).get("total_tokens", 0) for e in trace if e["ev"] == "call_end"),
    }


async def run_matrix(
    out_dir: str | Path,
    matrix: Matrix,
    execute: Execute,
    pace: Callable[[RunSpec], Awaitable[None]] | None = None,
) -> list[dict]:
    """Do every run not yet finished. `pace` is awaited before each one (rate limits)."""
    if matrix.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if matrix.mode == "live" and REPLAY_ONLY & set(matrix.systems):
        raise ValueError(f"{sorted(REPLAY_ONLY & set(matrix.systems))} only run in replay mode")
    out = Path(out_dir)
    (out / "traces").mkdir(parents=True, exist_ok=True)
    manifest = json.loads(json.dumps(asdict(matrix)))
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(f"{out} holds runs made with different settings or code")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=1))

    # Discarded runs are done again; everything else, failures included, stands.
    finished = {r["run_id"] for r in read_results(out) if r["status"] != "discarded"}
    for spec in plan(matrix):
        if spec.run_id in finished:
            continue
        if pace:
            await pace(spec)
        trace_path = out / "traces" / f"{spec.run_id}.jsonl"
        if trace_path.exists():
            attempt = len(list(trace_path.parent.glob(f"{spec.run_id}.attempt-*"))) + 1
            trace_path.rename(trace_path.with_name(f"{spec.run_id}.attempt-{attempt}"))
        with Tracer(trace_path, spec.run_id) as tracer:
            try:
                page = await execute(spec, tracer)
                result = evaluate(spec, page, trace_path, tracer)
            except Unavailable:
                raise
            except Exception as error:  # the system under test failed: that counts against it
                result = {"status": "ok", "outcome": "error", "reason": repr(error)[:300]}
        row = {**asdict(spec), "mode": matrix.mode, **result}
        with (out / "results.jsonl").open("a+") as f:
            f.seek(0, 2)
            if f.tell():
                f.seek(f.tell() - 1)
                if f.read(1) != "\n":
                    f.write("\n")
            f.write(json.dumps(row) + "\n")
    return read_results(out)
