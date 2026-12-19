"""One benchmark run: open the task page, start the system, speak, collect what the page received.

Speech is scripted for now (text published word by word, with the true end of speech recorded); the
audio path replaces `speak` once the listener exists. Runs with scripted speech are not latency results.
"""

import asyncio
import contextlib
import time
from dataclasses import fields, replace

from bench import baseline, clock
from bench.runner import PageData, RateLimited, RunSpec, Unavailable
from bench.scenes import tasks
from deskpilot.execute.input import Opener
from deskpilot.infer.client import ModelClient
from deskpilot.infer.ledger import BudgetExceeded
from deskpilot.infer.parser import parse_line
from deskpilot.infer.prompt import build_request, wants_image
from deskpilot.infer.scheduler import Config
from deskpilot.listen.stop import is_stop
from deskpilot.main import run_agent, trace_intents
from deskpilot.state import Intent, Slot, now_ns
from deskpilot.trace import Tracer

OURS = "ours"
STABLE_MS = 200  # silence after which a listener calls the text stable
FINAL_AFTER_MS = 100  # and how much later the final text is there
WORD_MS = 120
REPUBLISH_MS = 50
# settings of our agent that hold while it is measured: a call that lost its picture to the rate limit
# would not be the system being benchmarked
MEASURING = {"text_when_limited": False}


def agent_config(measuring: bool) -> Config:
    known = {f.name for f in fields(Config)}
    return replace(Config(), **{k: v for k, v in MEASURING.items() if measuring and k in known})


async def speak(intents: Slot, sentences: tuple[str, ...], tracer: Tracer, gap_ms: int) -> None:
    """Publish the sentences as a listener would: partial text while speaking, then STABLE and FINAL.

    A word appears once it has been said. With less than `STABLE_MS` of silence between two sentences
    the listener hears one utterance, so the text just goes on growing.
    """
    if gap_ms < STABLE_MS:
        utterances = [[s.split() for s in sentences]]
    else:
        utterances = [[s.split()] for s in sentences]
    rev = 0
    last: Intent | None = None

    def put(intent: Intent) -> None:
        nonlocal last
        last = intent
        intents.put(intent)

    def voice() -> None:
        """Voice is heard again: the same text, but the silence is over."""
        if last:
            put(replace(last, state="SPEAKING", t_last_speech_ns=now_ns()))

    for goal, parts in enumerate(utterances, 1):
        onset = now_ns()
        voice()
        said: list[str] = []
        for number, words in enumerate(parts):
            if number:
                await asyncio.sleep(gap_ms / 1000)
                voice()
            for word in words:
                for _ in range(WORD_MS // REPUBLISH_MS):
                    await asyncio.sleep(REPUBLISH_MS / 1000)
                    voice()
                said.append(word)
                text = " ".join(said)
                rev += 1
                relation = "cancels" if is_stop(text) else "new"
                put(Intent(rev, goal, text, "SPEAKING", relation, onset, now_ns()))
            ended = now_ns()
            tracer.emit("speech_end_truth", t_ns=ended, scripted=True)
        await asyncio.sleep(STABLE_MS / 1000)
        put(replace(last, state="STABLE", t_last_speech_ns=ended))
        await asyncio.sleep(FINAL_AFTER_MS / 1000)
        put(replace(last, state="FINAL"))
        if goal < len(utterances):
            await asyncio.sleep(max(0, gap_ms - STABLE_MS - FINAL_AFTER_MS) / 1000)


class Run:
    """`execute` for the runner. `replay` is a started replay server, None for the live model.

    With `voice` (a started `bench.voice.Voice`) the instructions are heard, not scripted.
    """

    def __init__(
        self,
        stage,
        scenes,
        replay=None,
        oracle=None,
        idle_s: float = 3.0,
        max_s: float = 30.0,
        client=None,
        voice=None,
        measuring: bool = True,
    ):
        self.stage, self.scenes, self.replay, self.oracle = stage, scenes, replay, oracle
        self.idle_s, self.max_s = idle_s, max_s
        self.client = client  # makes the live model client, if not the plain one
        self.voice, self.measuring = voice, measuring

    def _model(self) -> ModelClient:
        if self.client:
            return self.client()
        return ModelClient(base_url=self.replay.base_url if self.replay else None)

    async def __call__(self, spec: RunSpec, tracer: Tracer) -> PageData:
        task = tasks.TASKS[spec.task]
        screen = self.stage.screen
        if self.replay:
            self.replay.reset(spec.scene_seed)
        if self.oracle:
            self.oracle.seed = spec.scene_seed
        await self.stage.open(self.scenes.task_url(spec.task, spec.run_id, spec.scene_seed))
        await self._wait(lambda: any(e["type"] == "ready" for e in self.scenes.events(spec.run_id)))
        offset_start = await clock.sample_offset_async(self.stage.page_now_ms)

        last = [time.monotonic()]
        mutated = [False]

        def emit(ev: str, t_ns: int | None = None, **extra) -> None:
            tracer.emit(ev, t_ns, **extra)
            last[0] = time.monotonic()
            if ev == "call_start" and task.mutation and not mutated[0]:
                mutated[0] = True
                self.scenes.mutate(spec.run_id)  # the page changes while the model is thinking

        intents, snapshots = Slot(), Slot()
        opener = Opener(screen.elements.goto)
        model = self._model()
        # a real listener traces its own intents
        jobs = [] if self.voice else [asyncio.create_task(trace_intents(intents, emit))]
        heard = self.voice.run(intents, emit) if self.voice else contextlib.nullcontext()
        try:
            if spec.system == OURS:
                await model.connect()
                jobs.append(
                    asyncio.create_task(
                        run_agent(
                            screen,
                            intents,
                            snapshots,
                            model,
                            opener,
                            emit,
                            scene=spec.task,
                            config=agent_config(self.measuring),
                        )
                    )
                )
                await self._wait(lambda: (s := snapshots.get()) is not None and s.sendable, jobs)
            else:
                settings = next(s for s in baseline.SYSTEMS if s.name == spec.system)
                screen.capture.set_active(True)
                watcher, taken = screen.watcher(), [0]

                async def capture():
                    taken[0] += 1
                    # the watcher's own snapshot, so the privacy rule is the same for every system
                    return await watcher._snapshot(taken[0], await screen.capture.next_frame(), settled=True)

                parts = baseline.Parts(
                    speech=intents,
                    capture=capture,
                    model=model,
                    new_model=self._model,
                    build_request=build_request,
                    wants_image=wants_image,
                    parse_line=parse_line,
                    input=screen.device,
                    emit=emit,
                    open_app=opener.open_app,
                    goto=opener.goto,
                )
                jobs.append(asyncio.create_task(baseline.run(parts, settings, scene=spec.task)))

            async with heard:
                if self.voice:
                    await self.voice.speak(task.utterances, tracer, spec.gap_ms, spec.repeat)
                else:
                    await speak(intents, task.utterances, tracer, spec.gap_ms)
                last[0] = time.monotonic()
                deadline = time.monotonic() + self.max_s
                while time.monotonic() - last[0] < self.idle_s and time.monotonic() < deadline:
                    self._check(jobs)
                    if self.voice:
                        self.voice.check()
                    await asyncio.sleep(0.05)
        except BudgetExceeded as error:
            kind = RateLimited if "per minute" in str(error) else Unavailable
            raise kind(str(error)) from error
        finally:
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            with contextlib.suppress(Exception):
                await model.aclose()
            screen.capture.set_active(False)

        await asyncio.sleep(0.2)  # the page's last reports
        offset_end = await clock.sample_offset_async(self.stage.page_now_ms)
        synthetic = bool(self.replay) and any(call.get("synthetic") for call in self.replay.log)
        return PageData(self.scenes.events(spec.run_id), offset_start, offset_end, synthetic)

    @staticmethod
    def _check(jobs: list[asyncio.Task]) -> None:
        """A system that crashed or stopped on its own is an error of that run."""
        for job in jobs:
            if job.done():
                job.result()
                raise RuntimeError("the system under test stopped")

    async def _wait(self, ready, jobs: list[asyncio.Task] = (), timeout_s: float = 10.0) -> None:
        deadline = time.monotonic() + timeout_s
        while not ready():
            self._check(jobs if self.voice else jobs[1:])
            if time.monotonic() > deadline:
                raise Unavailable("the page or the screen never became ready")
            await asyncio.sleep(0.02)
