"""One desktop benchmark run: set the windows up, start the system, speak, read the truth, judge.

`start` makes the system under test (the agent or one of the baselines) from the pieces of the run; the
baseline starter lives here, the agent's comes with the desktop wiring of `main.py`. Speech is scripted
or heard exactly as in the browser runs (`bench.execute.speak`, `bench.voice`).
"""

import asyncio
import contextlib
import time
from collections.abc import Callable
from typing import Any

from bench import baseline
from bench.desktop.baseline import desktop_capture
from bench.desktop.stage import Desktop, Running
from bench.desktop.tasks import TASKS, DesktopTask
from bench.execute import speak
from bench.runner import RunSpec, server_times
from deskpilot.infer.parser import parse_line
from deskpilot.infer.prompt import build_request, wants_image
from deskpilot.main import trace_intents
from deskpilot.state import Slot
from deskpilot.trace import Tracer, read_trace

Starter = Callable[[str, Slot, Callable, Running], "asyncio.Task"]


def baseline_starter(tracker, windows, elements, input_device, model, new_model, opener) -> Starter:
    """Starts B0, B1 or B1-fast on the desktop with the capture, elements and input the agent uses."""

    def start(system: str, intents: Slot, emit: Callable, run: Running) -> asyncio.Task:
        settings = next(s for s in baseline.SYSTEMS if s.name == system)
        parts = baseline.Parts(
            speech=intents,
            capture=desktop_capture(tracker, windows, elements),
            model=model,
            new_model=new_model,
            build_request=build_request,
            wants_image=wants_image,
            parse_line=parse_line,
            input=input_device,
            emit=emit,
            open_app=opener.open_app,
            goto=opener.goto,
        )
        return asyncio.create_task(baseline.run(parts, settings, scene=run.task.id))

    return start


def ours_starter(screen, model, measuring: bool = True, regret_ms: int | None = None) -> Starter:
    """Starts the agent on the desktop. "ours-always" is the same agent with a picture on every call."""
    from dataclasses import replace

    from bench.execute import agent_config
    from deskpilot.main import run_agent

    def start(system: str, intents: Slot, emit: Callable, run: Running) -> asyncio.Task:
        config = replace(
            agent_config(measuring), image="always" if system == "ours-always" else "when_needed"
        )
        if regret_ms is not None:
            config = replace(config, regret_ms=regret_ms)
        coro = run_agent(
            screen, intents, Slot(), model, screen.opener, emit, scene=run.task.id, config=config
        )
        return asyncio.create_task(coro)

    return start


COVER_IDLE_S = 12.0  # a covered target is watched for up to 10 s before the model is asked again
COVER_LIFT_S = 1.5  # the cover goes away this long after it was put up (the first click comes in between)


class DesktopRun:
    """`await run(spec, tracer)` returns the row fields of the run."""

    def __init__(
        self,
        desktop: Desktop,
        start: Starter,
        idle_s: float = 3.0,
        max_s: float = 40.0,
        voice=None,
        rewarm: bool = False,
    ) -> None:
        self.desktop, self.start = desktop, start
        self.voice = voice  # a started `bench.voice.Voice`: the instructions are heard, not scripted
        self.idle_s, self.max_s = idle_s, max_s
        self.rewarm = rewarm  # hear the warm-up sentence again before each run (all systems alike)

    async def __call__(self, spec: RunSpec, tracer: Tracer) -> dict:
        task = TASKS[spec.task]
        run = await self.desktop.prepare(task, spec.run_id)
        try:
            await self._go(spec, tracer, task, run)
            return self._judge(spec, tracer, task, run)
        finally:
            self.desktop.close(run)
            await self.desktop.gone(run)

    async def _disturb(self, run: Running, task: DesktopTask) -> None:
        await self.desktop.disturb(run, task.disturb)
        if task.disturb == "cover":
            await self.desktop.lift(run, COVER_LIFT_S)

    async def _go(self, spec: RunSpec, tracer: Tracer, task: DesktopTask, run: Running) -> None:
        last, disturbed, jobs = [time.monotonic()], [None], []

        def emit(ev: str, t_ns: int | None = None, **extra: Any) -> None:
            tracer.emit(ev, t_ns, **extra)
            last[0] = time.monotonic()
            if ev == "call_start" and task.disturb and disturbed[0] is None:
                disturbed[0] = asyncio.create_task(self._disturb(run, task))

        intents: Slot = Slot()
        # a real listener traces its own intents
        jobs = [] if self.voice else [asyncio.create_task(trace_intents(intents, emit))]
        jobs.append(self.start(spec.system, intents, emit, run))
        heard = self.voice.run(intents, emit) if self.voice else contextlib.nullcontext()
        over = asyncio.Event()

        async def act() -> None:
            try:
                if self.voice and self.rewarm:
                    await self.voice.rewarm()
                async with heard:
                    if self.voice:
                        await self.voice.speak(task.utterances, tracer, spec.gap_ms, spec.repeat)
                    else:
                        await speak(intents, task.utterances, tracer, spec.gap_ms)
                    last[0] = time.monotonic()
                    deadline = time.monotonic() + self.max_s
                    idle = max(self.idle_s, COVER_IDLE_S) if task.disturb == "cover" else self.idle_s
                    while time.monotonic() - last[0] < idle and time.monotonic() < deadline:
                        for job in jobs:
                            if job.done():
                                job.result()
                                raise RuntimeError("the system under test stopped")
                        if self.voice:
                            self.voice.check()
                        await asyncio.sleep(0.05)
                    tracer.emit("harness_end", idle_s=round(time.monotonic() - last[0], 2), limit_s=idle)
            finally:
                over.set()  # the watcher of the truth must stop whatever ended the run

        self.series = []
        runner = asyncio.create_task(act())
        try:
            self.series = await self.desktop.watch(run, over.is_set)
            await runner
        finally:
            for job in [runner, *jobs, *filter(None, disturbed)]:
                job.cancel()
            rest = [*filter(None, disturbed)]
            await asyncio.gather(*jobs, runner, *rest, return_exceptions=True)

    def _judge(self, spec: RunSpec, tracer: Tracer, task: DesktopTask, run: Running) -> dict:
        verdict = self.desktop.score(run, self.series)
        tracer.flush()
        trace = read_trace(tracer.path)
        truth = [e["t_ns"] for e in trace if e["ev"] == "speech_end_truth"]
        if not truth:
            return {"status": "discarded", "reason": "no speech_end_truth in the trace"}
        calls = [e for e in trace if e["ev"] == "call_start"]
        said = truth[-1]
        return {
            "status": "ok",
            "outcome": verdict.outcome,
            "latency_ms": None if verdict.correct_t_ns is None else (verdict.correct_t_ns - said) / 1e6,
            "wrong": verdict.wrong,
            "extra": verdict.extra,
            "states": list(verdict.states),
            "calls": len(calls),
            "first_call_mode": calls[0].get("mode") if calls else None,
            "tokens": sum(
                (e.get("usage") or {}).get("total_tokens", 0) for e in trace if e["ev"] == "call_end"
            ),
            **server_times(trace, said, verdict.correct_t_ns),
        }
