"""Spoken instructions for a benchmark run: our recorded clips, played into a virtual microphone.

One listener serves every run, so its models are loaded once. What it publishes and traces is passed on
to whichever run is being spoken to.
"""

import asyncio
import contextlib
import time
from collections.abc import Callable

from bench import player
from deskpilot.state import Intent, Slot

WARM_SENTENCE = "Scroll down."
WARM_TRIES = 20
WARM_WAIT_S = 3.0  # for the listener to answer one try, the first of which also loads its models
QUIET = ("FINAL", "IDLE")


class Voice:
    """`listener(emit)` makes a speech source; `mic` plays into the source it listens to."""

    def __init__(self, listener: Callable, mic, clips: Callable = player.benchmark_utterance) -> None:
        self.mic, self.clips = mic, clips
        self._listener = listener(self._emit)
        self._job: asyncio.Task | None = None
        self._out: Slot | None = None
        self._trace: Callable | None = None
        self.last: Intent | None = None

    async def __aenter__(self) -> "Voice":
        self._job = asyncio.create_task(self._listener.run(self))
        try:
            await self._warm()
        except BaseException:
            await self.__aexit__()
            raise
        return self

    async def __aexit__(self, *exc) -> None:
        self._job.cancel()
        await asyncio.gather(self._job, return_exceptions=True)

    def put(self, intent: Intent) -> None:
        self.last = intent
        if self._out:
            self._out.put(intent)

    def _emit(self, ev: str, t_ns: int | None = None, **extra) -> None:
        if self._trace:
            self._trace(ev, t_ns, **extra)

    def check(self) -> None:
        """A listener that gave up ends the benchmark: without it there is nothing to measure."""
        if self._job.done():
            self._job.result()
            raise RuntimeError("the listener stopped")

    async def _warm(self) -> None:
        """Speak until something is heard, then let that utterance end, so no run pays for the start."""
        audio, end_s = self.clips((WARM_SENTENCE,), 0, 0)
        for _ in range(WARM_TRIES):
            await asyncio.to_thread(self.mic.play, audio, end_s)
            deadline = time.monotonic() + WARM_WAIT_S
            while time.monotonic() < deadline:
                self.check()
                if self.last and self.last.state in QUIET:
                    return
                await asyncio.sleep(0.05)
        raise RuntimeError("the listener heard nothing from the virtual microphone")

    @contextlib.asynccontextmanager
    async def run(self, intents: Slot, emit: Callable):
        """Pass the listener's output to one run."""
        self._out, self._trace = intents, emit
        try:
            yield
        finally:
            self._out = self._trace = None

    async def speak(self, sentences: tuple[str, ...], tracer, gap_ms: int, take: int) -> None:
        audio, end_s = self.clips(sentences, gap_ms, take)
        played = await asyncio.to_thread(self.mic.play, audio, end_s)
        tracer.emit("speech_end_truth", t_ns=played.speech_end_ns)
