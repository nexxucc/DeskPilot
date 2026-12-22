"""The demo: you speak, the agent acts on our own pages, and this terminal says what happened.

    python -m bench.demo --practice   real desktop and microphone, stand-in model, no live calls
    python -m bench.demo              the same with the live model, at most nine calls
    python -m bench.demo --step 4     one step alone

Live, a step is only shown once the free plan's minute has room for its two calls with a picture.

Five steps, one after another. Say each line when it is shown, and keep your hands off mouse and keyboard.
Run it under the desktop lock. Escape pressed twice stops everything.
"""

import argparse
import asyncio
import contextlib
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from bench import live_check, power
from bench.oracle import Oracle
from bench.replay import ReplayServer
from bench.scenes import tasks
from bench.scenes.server import SceneServer
from deskpilot.execute.input import Opener
from deskpilot.infer.client import IMAGE_CHARGE, MODEL, data_dir
from deskpilot.infer.ledger import BudgetExceeded, Ledger
from deskpilot.main import run_agent
from deskpilot.state import Slot, normalise
from deskpilot.trace import Tracer

MAX_CALLS = 9
LOAD_S = 8.0  # the speech models load in their own process, which gives no sign when it is done
QUIET_S = 4.0  # this long with nothing happening after what was said ends a step
STEP_MAX_S = 45.0
BETWEEN_S = 2.0
_BOLD, _OFF = "\033[1;97;44m", "\033[0m"


@dataclass(frozen=True)
class Step:
    task: str
    say: str
    note: str = ""


STEPS = (
    Step("scroll-down", "Scroll down."),
    Step("moved", "Click the first result.", "a banner pushes the link down while the model thinks"),
    Step("flights", "Search for flights to London."),
    Step("replaced", "Scroll down... no, scroll up.", "one sentence, with a short pause before 'no'"),
    Step("reduced-motion", "Turn on reduced motion.", "two clicks: the menu, then the switch"),
)


_label = ""  # in front of every big line, so that no recording of a practice run passes for a live one


def big(text: str) -> None:
    print(f"\n{_BOLD}  {_label}{text}  {_OFF}", flush=True)


def announce(practice: bool) -> None:
    global _label
    _label = "PRACTICE  " if practice else ""
    big("stand-in model, the times mean nothing" if practice else f"live model: {MODEL} on Groq")


def minute_wait_s(ledger: Ledger, calls: int = 2) -> float:
    """Seconds until the limiter would take this many calls with a picture at once. Records nothing."""
    now = ledger.clock()
    spent = []
    if ledger.path.exists():
        with ledger.path.open() as f:
            spent = ledger._calls(f, now)
    try:
        ledger._check(spent, now, calls * IMAGE_CHARGE)
    except BudgetExceeded as why:
        if why.retry_after_s > 120:  # a daily limit: no point in waiting
            raise live_check.Abort(str(why)) from why
        return why.retry_after_s
    return 0.0


async def wait_for_room(ledger: Ledger, sleep=asyncio.sleep) -> None:
    while wait := minute_wait_s(ledger):
        big(f"waiting for the free plan limit: {math.ceil(wait)} s")
        await sleep(wait)


def stand_in(oracle: Oracle):
    """The stand-in model knows the task sentences; a corrected sentence counts by how it ends."""
    known = [normalise(s) for task in tasks.TASKS.values() for s in task.utterances]

    def answer(key, context):
        scene, step, instruction = key
        said = instruction.removeprefix("instruction ")
        said = next((s for s in known if said.endswith(s)), said)
        return oracle((scene, step, f"instruction {said}"), context)

    return answer


class Watch:
    """Follows one step: prints what was heard and done, and knows when nothing more is coming."""

    def __init__(self, on_call=None, clock=time.monotonic) -> None:
        self.on_call, self.clock = on_call, clock
        self.speech_end_ns: dict[int, int] = {}  # by goal, as the listener last reported it
        self.calls_open = 0
        self.said = False  # a finished sentence or a stop word arrived
        self.last = clock()
        self._shown = None

    def intent(self, intent) -> None:
        self.speech_end_ns[intent.goal] = intent.t_last_speech_ns
        finished = intent.state == "FINAL" or intent.relation == "cancels"
        if not intent.text or not (finished or intent.state == "STABLE"):
            return
        self.said |= finished
        self.last = self.clock()
        if (intent.goal, intent.text) == self._shown:
            return
        self._shown = intent.goal, intent.text
        stopped = "   -> STOP: cancelled, no model call" if intent.relation == "cancels" else ""
        big(f"HEARD: {intent.text}{stopped}")

    def event(self, ev: str, t_ns: int | None = None, **extra) -> None:
        if ev == "call_start":
            self.calls_open += 1
            if self.on_call:
                self.on_call()
        elif ev == "call_end":
            self.calls_open -= 1
        elif ev == "action":
            ended = self.speech_end_ns.get(extra.get("goal"))
            after = ""
            if ended is not None:
                after = f"   about {((t_ns or time.monotonic_ns()) - ended) / 1e6:.0f} ms after you stopped"
            big(f"DONE: {extra.get('verb')}{after}")
        elif ev == "guard" and extra.get("outcome") == "waiting" and extra.get("reason") == "rate_limit":
            wait = extra.get("wait_s", 0)
            big(f"waiting for the free plan limit: {math.ceil(wait)} s")
            self.last = self.clock() + wait  # the call is made again then: the step is not over
            return
        elif ev == "guard" and extra.get("outcome") == "dropped":
            print(f"  not done: {extra.get('reason')}", flush=True)
        elif ev == "goal_failed":
            big(f"FAILED: {extra.get('reason')}")
        else:
            return
        self.last = self.clock()

    def finished(self) -> bool:
        return self.said and self.calls_open <= 0 and self.clock() - self.last >= QUIET_S


async def run_step(
    step: Step, number: int, stage, scenes, spoken: Slot, model, watch: Watch, emit, ready=None
) -> None:
    """One page, one agent. Only what is said from now on reaches it."""
    run = f"demo{number}"
    await stage.open(scenes.task_url(step.task, run, 100 + number))
    async with asyncio.timeout(10):
        while not (run in scenes.runs and any(e["type"] == "ready" for e in scenes.events(run))):  # noqa: ASYNC110
            await asyncio.sleep(0.05)
    if ready:
        await ready()
    before = spoken.get().goal if spoken.get() else -1
    mine: Slot = Slot()
    mutated = False

    def on_call() -> None:
        nonlocal mutated
        if tasks.TASKS[step.task].mutation and not mutated:
            mutated = True
            scenes.mutate(run)

    watch.on_call = on_call

    async def forward() -> None:
        version = 0
        while True:
            version = await spoken.changed(version)
            intent = spoken.get()
            if intent.goal > before:
                watch.intent(intent)
                mine.put(intent)

    jobs = [
        asyncio.create_task(forward()),
        asyncio.create_task(
            run_agent(stage.screen, mine, Slot(), model, Opener(stage.screen.elements.goto), emit, step.task)
        ),
    ]
    big(f"STEP {number + 1}/{len(STEPS)} - SAY: {step.say}" + (f"   ({step.note})" if step.note else ""))
    try:
        deadline = time.monotonic() + STEP_MAX_S
        while not watch.finished() and time.monotonic() < deadline:
            for job in jobs:
                if job.done():
                    job.result()
            await asyncio.sleep(0.1)
        if not watch.said:
            print("  nothing heard: next step", flush=True)
    finally:
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)


async def demo(
    stage, scenes, speech, make_model, out: Path, ready=None, load_s: float = LOAD_S, room=None, only=None
) -> None:
    """`speech` is any speech source; `make_model` takes nothing and returns the model client.

    `room` is awaited before each step is shown; `only` is the number of the one step to run.
    """
    spoken: Slot = Slot()
    watch = Watch()
    with Tracer(out, "demo") as tracer:

        def emit(ev: str, t_ns: int | None = None, **extra) -> None:
            tracer.emit(ev, t_ns, **extra)
            watch.event(ev, t_ns, **extra)

        listener = asyncio.create_task(speech(tracer.emit).run(spoken))
        model = make_model()
        try:
            print("Loading the speech models, do not speak yet.", flush=True)
            await asyncio.sleep(load_s)
            await model.connect()
            for number, step in enumerate(STEPS):
                if only not in (None, number + 1):
                    continue
                if room:
                    await room()
                if listener.done():
                    listener.result()
                watch.said, watch.calls_open = False, 0
                await run_step(step, number, stage, scenes, spoken, model, watch, emit, ready)
                await asyncio.sleep(BETWEEN_S)
        finally:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)
            await model.aclose()


async def _front(stage) -> None:
    """Keys go to the focused window: wait for the user to give it back rather than give up."""
    for left in range(30, -1, -1):
        try:
            return await live_check.require_front(stage)
        except live_check.Abort as why:
            if not left:
                raise
            if left % 5 == 0:
                big(f"Click the demo browser window ({why})")
            await asyncio.sleep(1)


async def desktop(practice: bool, out: Path, only: int | None = None) -> None:
    from deskpilot.listen.speech import MicSpeech

    made: list = []
    scenes, oracle = SceneServer().start(), Oracle()
    replay = None
    if practice:
        replay = ReplayServer(
            {}, live_check.REHEARSAL_DELAYS, allow_synthetic=True, answer=stand_in(oracle)
        ).start()
    else:
        await live_check.Capped([]).aclose()  # fails now, not later, if there is no API key
    where = {"base_url": replay.base_url} if replay else {}
    task = asyncio.current_task()
    try:
        async with live_check.shared_browser(scenes, task.cancel) as stage:
            await demo(
                stage,
                scenes,
                lambda emit: MicSpeech(emit=emit),
                lambda: live_check.Capped(made, limit=MAX_CALLS, **where),
                out,
                ready=lambda: _front(stage),
                room=None if practice else lambda: wait_for_room(Ledger(data_dir() / "api-ledger.jsonl")),
                only=only,
            )
    finally:
        if replay:
            replay.stop()
        scenes.stop()
        kind = "stand-in" if practice else "live"
        print(f"\n{len(made)} {kind} model calls. Trace: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--practice", action="store_true", help="stand-in model, no live calls")
    parser.add_argument("--step", type=int, choices=range(1, len(STEPS) + 1), help="run this step alone")
    args = parser.parse_args()
    out = data_dir() / "tmp" / "demo" / f"{'practice' if args.practice else 'live'}-{int(time.time())}.jsonl"
    if not power.on_mains():
        print(f"WARNING: {power.ON_BATTERY}. The times shown will be too long.")
    announce(args.practice)
    try:
        asyncio.run(desktop(args.practice, out, args.step))
    except asyncio.CancelledError:
        print("Stopped by Escape twice.")
    except Exception as error:  # say why, after everything has been released
        if isinstance(live_check.first_error(error), live_check.Abort):
            sys.exit(f"Aborted: {live_check.first_error(error)}")
        sys.exit(live_check.report_crash(error, out.parent))


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        main()
