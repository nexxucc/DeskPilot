"""Live listening: microphone -> pause detector -> recogniser -> intents, in its own process."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import multiprocessing as mp
import os
from collections import deque
from collections.abc import Callable
from concurrent.futures import Executor, ThreadPoolExecutor

import numpy as np

from deskpilot.listen import audio
from deskpilot.listen.intent import IntentTracker
from deskpilot.listen.rolling import Rolling
from deskpilot.state import Intent, Slot, now_ns

LEAD = 16  # blocks (0.5 s) kept from before the detector noticed speech
STOP_BLOCKS = 4 * audio.RATE // audio.BLOCK  # longer than any stop phrase
log = logging.getLogger(__name__)


class Listener:
    """One block at a time in, intents out. Decoding runs on `pool`, so blocks keep flowing."""

    def __init__(
        self,
        detect: Callable[[np.ndarray], bool],
        decode: Callable[[np.ndarray], str],
        pool: Executor,
        tracker: IntentTracker | None = None,
    ) -> None:
        self._detect, self._decode, self._pool = detect, decode, pool
        self.tracker = tracker or IntentTracker()
        self._lead: deque[np.ndarray] = deque(maxlen=LEAD)
        self._heard: list[np.ndarray] = []  # the open utterance
        self._jobs: deque = deque()  # (utterance, future, kind), in the order spoken
        self._roll = Rolling()
        self._fed = 0  # samples so far
        self._speaking = False
        self._paused_at = 0  # index in `_heard` of the latest pause
        self._part_from = 0  # where the speech after a pause begins; 0 = there was none
        self._closing = False

    def feed(self, block: np.ndarray, t_ns: int) -> list[Intent]:
        speaking = self._detect(block)
        paused = self._speaking and not speaking
        self._speaking = speaking
        before = self.tracker.utterance
        out = self.tracker.voice(speaking, t_ns)
        if self.tracker.utterance != before:
            self._heard = list(self._lead)
            self._paused_at = self._part_from = 0
            self._closing = False
        elif speaking and self._paused_at:
            self._part_from = self._paused_at
        if self.tracker.open:
            self._heard.append(block)
        self._lead.append(block)
        self._fed += len(block)
        span = self._roll.span(speaking and self.tracker.open, self._fed)
        if self.tracker.overlong(t_ns):
            out += self._close(t_ns)
        elif paused and self.tracker.open:
            self._paused_at = len(self._heard)
            self._skip_partials()
            self._submit(self._heard, "pause")
        elif span:
            self._partial(span[1] - span[0])
        while self._jobs and self._jobs[0][1].done():
            utterance, job, kind = self._jobs.popleft()
            if job.cancelled():
                continue
            if kind != "close":
                out += self.tracker.heard(utterance, job.result(), complete=kind == "pause")
            elif utterance == self.tracker.utterance:
                out += self.tracker.close(t_ns, job.result())
        return out

    def _submit(self, blocks: list[np.ndarray], kind: str) -> None:
        job = self._pool.submit(self._decode, np.concatenate(blocks))
        self._jobs.append((self.tracker.utterance, job, kind))

    def _skip_partials(self) -> None:
        """A partial that has not started is of no use once the pause's decode is wanted: it
        would only stand in front of it. One already running cannot be stopped."""
        for _, job, kind in self._jobs:
            if kind == "partial":
                job.cancel()

    def _partial(self, samples: int) -> None:
        """Decode the latest `samples` while speech goes on, unless the decoder is still behind."""
        if not any(kind == "partial" and not job.done() for _, job, kind in self._jobs):
            self._submit(self._heard[-(samples // audio.BLOCK) :], "partial")

    def _close(self, t_ns: int) -> list[Intent]:
        """Too long to be a request. A short last part is decoded, in case it says to stop."""
        if self._closing:
            return []
        part = self._heard[self._part_from :] if self._part_from else []
        if not part or len(part) > STOP_BLOCKS:
            return self.tracker.close(t_ns, "")
        self._closing = True
        self._submit(part, "close")
        return []


def _listen(source: str | None, out, after: Intent | None) -> None:
    from deskpilot.listen.stt import Parakeet, PauseDetector

    decode, detect = Parakeet(), PauseDetector()
    diary = _Diary(os.environ.get("DESKPILOT_LISTEN_LOG"))
    with ThreadPoolExecutor(1) as pool:
        listener = Listener(detect, diary.timed(decode), pool, IntentTracker(after=after))
        for block in audio.blocks(source):
            diary.block()
            for intent in listener.feed(block, now_ns()):
                out.send((now_ns(), intent))
                diary.sent(intent)


class _Diary:
    """With DESKPILOT_LISTEN_LOG set, one JSON line per decode (queue wait, run time) and per intent sent
    (how far the blocks are behind the clock), to find where the time between speech and intent goes."""

    def __init__(self, path: str | None) -> None:
        self._file = open(path, "a", buffering=1, encoding="utf-8") if path else None  # noqa: SIM115
        self._first, self._count = 0, 0

    def block(self) -> None:
        if self._file:
            self._first = self._first or now_ns()
            self._count += 1

    def _write(self, **fields) -> None:
        self._file.write(json.dumps({"t_ns": now_ns(), **fields}) + "\n")

    def sent(self, intent: Intent) -> None:
        if self._file:
            behind = (now_ns() - self._first) // 1_000_000 - self._count * audio.BLOCK * 1000 // audio.RATE
            self._write(ev="intent", state=intent.state, rev=intent.rev, behind_ms=behind)

    def timed(self, decode: Callable[[np.ndarray], str]) -> Callable[[np.ndarray], str]:
        if not self._file:
            return decode

        def run(samples: np.ndarray) -> str:
            started = now_ns()
            text = decode(samples)
            self._write(
                ev="decode", seconds=round(len(samples) / audio.RATE, 2), run_ms=(now_ns() - started) // 10**6
            )
            return text

        return run


class _Died(Exception):
    pass


class MicSpeech:
    """A `SpeechSource` fed by the microphone, or by the PipeWire source named `source`.

    A listening process that dies is started again once; `run` raises the second time."""

    def __init__(
        self,
        source: str | None = None,
        emit: Callable[..., None] = lambda *a, **k: None,
        listen: Callable = _listen,
    ) -> None:
        self._source, self._emit, self._listen = source, emit, listen
        self._last: Intent | None = None

    async def run(self, out: Slot[Intent]) -> None:
        try:
            await self._once(out)
        except _Died as died:
            log.warning("listening stopped (%s), starting it again", died)
            # a tracer that does not know the event must not end the run
            with contextlib.suppress(ValueError):
                self._emit("stt_restart", now_ns(), reason=str(died))
            try:
                await self._once(out)
            except _Died as again:
                message = f"listening failed twice ({again}); check the microphone and data/models"
                raise RuntimeError(message) from None

    async def _once(self, out: Slot[Intent]) -> None:
        context = mp.get_context("spawn")
        receive, send = context.Pipe(duplex=False)
        args = (self._source, send, self._last)
        process = context.Process(target=self._listen, args=args, daemon=True)
        process.start()
        send.close()  # so that a dead process reads as end of file
        loop = asyncio.get_running_loop()
        readable = asyncio.Event()
        loop.add_reader(receive.fileno(), readable.set)
        try:
            while True:
                await readable.wait()
                readable.clear()
                while receive.poll():
                    try:
                        t_ns, intent = receive.recv()
                    except EOFError:
                        process.join(timeout=2)
                        raise _Died(f"exit code {process.exitcode}") from None
                    self._trace(t_ns, intent, self._last)
                    self._last = intent
                    out.put(intent)
        finally:
            loop.remove_reader(receive.fileno())
            process.terminate()
            process.join(timeout=2)
            receive.close()

    def _trace(self, t_ns: int, intent: Intent, last: Intent | None) -> None:
        """Speech onsets and changes, not the repeats that only move `t_last_speech_ns`."""
        fields = {"rev": intent.rev, "goal": intent.goal, "text": intent.text}
        fields.update(state=intent.state, relation=intent.relation)
        if intent.state == "SPEAKING" and (last is None or intent.t_onset_ns != last.t_onset_ns):
            self._emit("speech_onset", t_ns, **fields)
        if last is None or (intent.rev, intent.state) != (last.rev, last.state):
            self._emit("intent", t_ns, **fields)
