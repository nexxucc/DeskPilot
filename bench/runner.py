"""Run every (system, task, repeat) in an interleaved order and record what happened.

Output directory: `manifest.json`, one trace per run in `traces/`, one line per finished run in
`results.jsonl`. Running again with the same settings resumes; different settings or code are refused.

How one run is carried out (page, audio, system under test) is the `execute` argument.
"""

import asyncio
import json
import random
import re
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
    gap_ms: int = tasks.JOIN_GAP_MS


@dataclass(frozen=True)
class Matrix:
    mode: str
    systems: tuple[str, ...]
    tasks: tuple[str, ...]
    repeats: int
    seed: int
    commit: str
    settings: dict = field(default_factory=dict)  # every setting of every system, for the record
    gap_ms: int = tasks.JOIN_GAP_MS


@dataclass(frozen=True)
class PageData:
    events: list[dict]
    offset_start_ns: int
    offset_end_ns: int
    synthetic: bool = False  # a hand-written model answer was served


class Unavailable(Exception):
    """The harness could not do the run (browser gone, call budget spent). Not a result."""


class RateLimited(Exception):
    """A call was refused for the per-minute limit: the run says nothing about the system."""


class Disturbed(Exception):
    """Something from outside got into the run, such as the user's mouse: it says nothing either."""


LIMIT_TRIES = 3
LIMIT_REASON = "rate limit"
# a refusal as the model client, the call budget and the scheduler word it
_REFUSED = re.compile(r"HTTP 429|live call refused|per minute")


def rate_limited(trace: list[dict], result: dict) -> bool:
    """Whether the run waited for, or lost a call to, a rate limit. Its times must not be reported."""
    said = [result.get("reason", "")]
    for e in trace:
        if e["ev"] == "guard" and e.get("outcome") == "waiting" and e.get("reason") == "rate_limit":
            return True
        if e["ev"] == "call_end":
            said.append(e.get("finish", ""))
        if e["ev"] == "goal_failed":
            said.append(e.get("reason", ""))
    return any(_REFUSED.search(str(text)) for text in said)


Execute = Callable[[RunSpec, Tracer], Awaitable[PageData | dict]]


def plan(matrix: Matrix) -> list[RunSpec]:
    """Each repeat visits the tasks in a new order, and each task the systems in a new order."""
    rng = random.Random(f"order|{matrix.seed}")
    specs: list[RunSpec] = []
    for repeat in range(matrix.repeats):
        for task in rng.sample(matrix.tasks, len(matrix.tasks)):
            scene_seed = random.Random(f"{matrix.seed}|{task}|{repeat}").randrange(1_000_000)
            for system in rng.sample(matrix.systems, len(matrix.systems)):
                run_id = f"r{len(specs):05d}"
                specs.append(RunSpec(run_id, system, task, repeat, scene_seed, matrix.gap_ms))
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


CLOCK_SLACK_NS = 5_000_000  # a page time converted to our clock may come out a little early


def extra_actions(trace: list[dict], met_ns: int | None, by_action: bool) -> int:
    """Agent actions after the goal was met, counted apart from wrong ones.

    With `by_action` the goal was met by an action's effect, and that action is the last one before it.
    Otherwise it was met by something the agent did not do, and every later action is extra.
    """
    if met_ns is None:
        return 0
    times = [e["t_ns"] for e in trace if e["ev"] == "action"]
    if by_action and any(t <= met_ns + CLOCK_SLACK_NS for t in times):
        return sum(t > met_ns + CLOCK_SLACK_NS for t in times)
    return sum(t > met_ns for t in times)


def server_times(trace: list[dict], said_ns: int, effect_ns: int | None) -> dict:
    """What the model server says it spent on each call, and the latency with its queue taken out.

    Only queueing between the end of speech and the effect is taken out: a call made while the user was
    still speaking may have queued at no cost. A call's queue is taken to begin when the call does.
    Calls with no usage (cancelled ones) are left as they are.
    """
    usage = {e.get("gen"): e.get("usage") or {} for e in trace if e["ev"] == "call_end"}
    queue_ms, prompt_ms, waited_ns = [], [], 0.0
    for call in (e for e in trace if e["ev"] == "call_start"):
        said = usage.get(call.get("gen"), {})
        if "prompt_time" in said:
            prompt_ms.append(round(said["prompt_time"] * 1000, 1))
        if "queue_time" in said:
            queue_ms.append(round(said["queue_time"] * 1000, 1))
            if effect_ns is not None:
                until = min(call["t_ns"] + said["queue_time"] * 1e9, effect_ns)
                waited_ns += max(0.0, until - max(call["t_ns"], said_ns))
    without = None if effect_ns is None else (effect_ns - said_ns - waited_ns) / 1e6
    return {"queue_ms": queue_ms, "prompt_ms": prompt_ms, "latency_no_queue_ms": without}


def evaluate(spec: RunSpec, page: PageData, trace_path: Path, tracer: Tracer) -> dict:
    """Add the page's events to the trace and judge the run."""
    if page.synthetic:
        return {"status": "synthetic"}
    verdict = tasks.score(spec.task, spec.scene_seed, page.events)

    def to_ns(t_ms: float) -> int:
        return clock.to_monotonic_ns(t_ms, page.offset_start_ns, page.offset_end_ns)

    try:
        correct_ns = None if verdict["correct_t_ms"] is None else to_ns(verdict["correct_t_ms"])
        met_ns = None if verdict["met_t_ms"] is None else to_ns(verdict["met_t_ms"])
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
    said = tasks.TASKS[spec.task].met_when_said
    by_action = not said and any(
        e["type"] in INPUT_EVENTS and e["t_ms"] == verdict["met_t_ms"] for e in page.events
    )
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
        "extra": extra_actions(trace, truth[-1] if said else met_ns, by_action),
        "mutated": verdict["mutated"],
        "cut_short": cut_short(trace, tasks.TASKS[spec.task].utterances),
        "calls": len(calls),
        "first_call_mode": calls[0].get("mode") if calls else None,
        "tokens": sum((e.get("usage") or {}).get("total_tokens", 0) for e in trace if e["ev"] == "call_end"),
        **server_times(trace, truth[-1], correct_ns),
    }


async def _one(out: Path, spec: RunSpec, execute: Execute) -> dict:
    trace_path = out / "traces" / f"{spec.run_id}.jsonl"
    if trace_path.exists():
        attempt = len(list(trace_path.parent.glob(f"{spec.run_id}.attempt-*"))) + 1
        trace_path.rename(trace_path.with_name(f"{spec.run_id}.attempt-{attempt}"))
    limited, disturbed = False, ""  # reasons to discard the run
    with Tracer(trace_path, spec.run_id) as tracer:
        try:
            page = await execute(spec, tracer)
            # a desktop run is judged from the app itself and hands back its row fields
            result = page if isinstance(page, dict) else evaluate(spec, page, trace_path, tracer)
        except Unavailable:
            raise
        except RateLimited:
            limited, result = True, {}
        except Disturbed as error:
            disturbed, result = str(error), {}
        except Exception as error:  # the system under test failed: that counts against it
            result = {"status": "ok", "outcome": "error", "reason": repr(error)[:300]}
    if limited or rate_limited(read_trace(trace_path), result):
        return {"status": "discarded", "reason": LIMIT_REASON}
    if disturbed:
        return {"status": "discarded", "reason": disturbed, "again": True}
    return result


async def run_matrix(
    out_dir: str | Path,
    matrix: Matrix,
    execute: Execute,
    pace: Callable[[RunSpec], Awaitable[None]] | None = None,
    limit_wait_s: float = 60.0,
    stamp: Callable[[], Awaitable[dict]] | None = None,
    machine: dict | None = None,
) -> list[dict]:
    """Do every run not yet finished. `pace` is awaited before each one (rate limits).

    A run that met a rate limit is discarded and done again after `limit_wait_s`, `LIMIT_TRIES` times
    at most; if it is still refused, starting the matrix again takes it up once more.
    `stamp` is awaited just before each attempt and its fields go into that attempt's row. `machine`, the
    state at the first start, is kept in the manifest and is not part of what has to match later.
    """
    if matrix.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if matrix.mode == "live" and REPLAY_ONLY & set(matrix.systems):
        raise ValueError(f"{sorted(REPLAY_ONLY & set(matrix.systems))} only run in replay mode")
    single = [t for t in matrix.tasks if t in tasks.TASKS and len(tasks.TASKS[t].utterances) < 2]
    if matrix.gap_ms != tasks.JOIN_GAP_MS and single:
        raise ValueError(f"another gap between sentences only makes sense with two sentences: {single}")
    out = Path(out_dir)
    (out / "traces").mkdir(parents=True, exist_ok=True)
    manifest = json.loads(json.dumps(asdict(matrix)))
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        kept = json.loads(manifest_path.read_text())
        kept.pop("machine", None)
        if kept != manifest:
            raise ValueError(f"{out} holds runs made with different settings or code")
    else:
        first = {"machine": machine} if machine else {}
        manifest_path.write_text(json.dumps(manifest | first, indent=1))

    # Discarded runs are done again; everything else, failures included, stands.
    finished = {r["run_id"] for r in read_results(out) if r["status"] != "discarded"}
    for spec in plan(matrix):
        if spec.run_id in finished:
            continue
        wait_s = 0.0
        for _ in range(LIMIT_TRIES):
            await asyncio.sleep(wait_s)
            if pace:
                await pace(spec)
            state = await stamp() if stamp else {}
            result = await _one(out, spec, execute)
            limited = result.get("reason") == LIMIT_REASON
            again, wait_s = result.pop("again", limited), limit_wait_s if limited else 0.0
            row = {**asdict(spec), "mode": matrix.mode, **state, **result}
            with (out / "results.jsonl").open("a+") as f:
                f.seek(0, 2)
                if f.tell():
                    f.seek(f.tell() - 1)
                    if f.read(1) != "\n":
                        f.write("\n")
                f.write(json.dumps(row) + "\n")
            if not again:
                break
    return read_results(out)
