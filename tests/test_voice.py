import asyncio
import dataclasses
from types import SimpleNamespace

import pytest

from bench import execute, runner, voice
from deskpilot.infer.scheduler import Config
from deskpilot.state import Intent, Slot


class Ears:
    """A listener that hears whatever the pretend microphone plays."""

    def __init__(self, emit):
        self.emit, self.heard = emit, asyncio.Queue()

    async def run(self, out):
        rev, last = 0, ""
        while True:
            text = await self.heard.get()
            if rev:  # as the real one: new speech first repeats the last text
                out.put(Intent(rev, rev, last, "SPEAKING", "new", 0, 0))
                self.emit("intent", 4, rev=rev, text=last)
            rev, last = rev + 1, text
            out.put(Intent(rev, rev, text, "FINAL", "new", 0, 0))
            self.emit("intent", 5, rev=rev, text=text)


async def test_one_listener_serves_each_run_in_turn():
    loop = asyncio.get_running_loop()
    ears, traced = [], []

    def listener(emit):
        ears.append(Ears(emit))
        return ears[0]

    def play(audio, end_s):
        loop.call_soon_threadsafe(ears[0].heard.put_nowait, audio)
        return SimpleNamespace(speech_end_ns=123)

    mic = SimpleNamespace(play=play)

    def clips(sentences, gap_ms, take):
        return f"{sentences[0]} take {take}", 1.0

    tracer = SimpleNamespace(emit=lambda ev, t_ns=None, **extra: traced.append((ev, t_ns)))
    async with voice.Voice(listener, mic, clips) as heard:
        assert traced == []  # the warm-up belongs to no run
        intents, seen = Slot(), []
        intents.put = lambda intent, put=intents.put: (seen.append(intent.text), put(intent))
        async with heard.run(intents, tracer.emit):
            await heard.speak(("Click it.",), tracer, 400, 3)
            await asyncio.sleep(0.05)
        assert seen == ["Click it. take 3"]  # never the warm-up sentence
        assert sorted(traced) == [("intent", 5), ("speech_end_truth", 123)]


def test_the_text_fallback_is_off_only_while_measuring():
    if "text_when_limited" not in {f.name for f in dataclasses.fields(Config)}:
        pytest.skip("the agent has no such setting yet")
    assert execute.agent_config(measuring=True).text_when_limited is False
    assert execute.agent_config(measuring=False).text_when_limited is True


@pytest.mark.parametrize(
    "event",
    [
        {"ev": "guard", "outcome": "waiting", "reason": "rate_limit"},
        {"ev": "call_end", "finish": "error: model call failed with HTTP 429: slow down"},
        {"ev": "goal_failed", "reason": "live call refused: over 8000 tokens per minute; retry in 9 s"},
    ],
)
def test_a_run_that_met_the_rate_limit_is_recognised(event):
    assert runner.rate_limited([event], {})
    assert not runner.rate_limited([{"ev": "call_end", "finish": "ok"}], {"status": "ok"})


async def test_a_rewarm_waits_for_new_speech_and_reaches_no_run():
    loop = asyncio.get_running_loop()
    ears, seen = [], []

    def listener(emit):
        ears.append(Ears(emit))
        return ears[0]

    def play(audio, end_s):
        loop.call_soon_threadsafe(ears[0].heard.put_nowait, audio)
        return SimpleNamespace(speech_end_ns=1)

    mic = SimpleNamespace(play=play)
    async with voice.Voice(listener, mic, lambda sentences, gap, take: (sentences[0], 1.0)) as heard:
        before = heard.last.rev
        await heard.rewarm()
        assert heard.last.rev == before + 1  # it was heard again, not taken from the first warm-up
        intents = Slot()
        intents.put = lambda intent, put=intents.put: (seen.append(intent.text), put(intent))
        async with heard.run(intents, lambda *a, **k: None):
            await asyncio.sleep(0.05)
        assert seen == []
