import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from bench import baseline
from deskpilot.state import FrameRef

MS = 1_000_000


class Slot:
    def __init__(self):
        self.value, self.version, self.event = None, 0, asyncio.Event()

    def put(self, value):
        self.value, self.version = value, self.version + 1
        self.event.set()
        self.event = asyncio.Event()

    def get(self):
        return self.value

    async def changed(self, since):
        while self.version <= since:
            await self.event.wait()
        return self.version


class Model:
    def __init__(self, log, answers):
        self.log, self.answers, self.last_stats = log, answers, NS(usage={"total_tokens": 7})

    async def connect(self):
        self.log.append("connect")

    async def aclose(self):
        self.log.append("close")

    async def stream(self, request):
        self.log.append(("call", request.step, bool(request.image), tuple(request.history)))
        answer = self.answers.pop(0)
        for i in range(0, len(answer), 3):
            yield answer[i : i + 3]


class Device:
    def __init__(self, log):
        self.log = log

    def __getattr__(self, name):
        async def record(*args):
            self.log.append((name, *args))

        return record


def parse(line):
    verb, _, rest = line.partition(" ")
    if verb in ("done", "wait", "none"):
        return NS(verb=verb, args=(), target=None, line=line)
    if verb == "click":
        return NS(verb=verb, args=(), target=rest, line=line)
    if verb == "scroll":
        return NS(verb=verb, args=(rest, 3), target=None, line=line)
    return NS(line=line)


def make(answers):
    log, events, speech = [], [], Slot()
    element = NS(id="e1", role="button", name="Close", rect=NS(x=10, y=20, w=30, h=40))
    # A captured window that does not start at the screen's top-left.
    frame = FrameRef(1920, 1080, None, lambda raw: b"jpeg", x=100, y=50)

    async def capture():
        return NS(elements=(element,), frame=frame, sendable=True)

    def build(snapshot, instruction, history, image, *, scene, step, max_tokens):
        return NS(image=image, history=list(history), step=step)

    parts = baseline.Parts(
        speech=speech,
        capture=capture,
        model=Model(log, answers),
        new_model=lambda: Model(log, answers),
        build_request=build,
        wants_image=lambda *, call_index, elements, force: call_index == 0 or force,
        parse_line=parse,
        input=Device(log),
        emit=lambda ev, **extra: events.append((ev, extra)),
    )
    return parts, log, events


def intent(state="FINAL", ago_ms=10_000, text="dismiss this", rev=1, goal=1, relation="new"):
    last = time.monotonic_ns() - ago_ms * MS
    return NS(text=text, state=state, rev=rev, goal=goal, relation=relation, t_last_speech_ns=last)


async def run_until_idle(parts, settings, idle_s=0.1):
    """The loop never ends by itself; give it time to go quiet, then stop it."""
    task = asyncio.create_task(baseline.run(parts, settings))
    await asyncio.wait([task], timeout=idle_s)
    assert not task.done(), task.exception()
    task.cancel()
    await asyncio.wait([task])


def quick(settings):
    return replace(settings, settle_ms=0, wait_ms=0)


async def test_endpoint_waits_for_the_final_text_and_the_silence():
    speech = Slot()
    task = asyncio.create_task(baseline.endpoint(speech, replace(baseline.B1, silence_ms=100)))
    speech.put(intent("SPEAKING", ago_ms=500))
    await asyncio.sleep(0.02)
    assert not task.done()
    start = time.monotonic()
    speech.put(intent("FINAL", ago_ms=0))
    await task
    assert 0.09 <= time.monotonic() - start < 0.4


async def test_b1_reuses_one_connection_and_sends_the_image_once():
    parts, log, events = make(["click e1\n", "done\n"])
    parts.speech.put(intent())
    await run_until_idle(parts, quick(baseline.B1))
    assert log == [
        "connect",
        ("call", 0, True, ()),
        ("move", 25, 40),
        ("click", "left"),
        ("call", 1, False, ('click e1  (button "Close")',)),
    ]
    names = [ev for ev, _ in events]
    assert names[:6] == ["call_start", "first_token", "call_end", "cmd_emitted", "action", "call_start"]
    assert events[4][1] == {"gen": 1, "rev": 1, "goal": 1, "verb": "click", "x": 25, "y": 40}
    first = events[0][1]
    assert first["listed"] and first["listed_count"] == len(first["listed"])  # ids only, no titles


async def test_b0_opens_a_new_connection_per_call_and_always_sends_the_image():
    parts, log, _ = make(["scroll down\n", "done\n"])
    parts.speech.put(intent())
    await run_until_idle(parts, quick(baseline.B0))
    calls = [e for e in log if e[0] == "call"]
    assert [c[2] for c in calls] == [True, True]
    assert "connect" not in log and log.count("close") == 3
    assert ("move", 1060, 590) in log and ("scroll", 0, 3) in log


async def test_nothing_runs_from_an_unfinished_line_or_after_a_bad_target():
    parts, log, events = make(["click e1"])
    parts.speech.put(intent())
    await run_until_idle(parts, quick(baseline.B1))
    assert not [e for e in log if e[0] in ("move", "click")]
    parts, log, events = make(["click e9\nclick e1\n", "none\n"])
    parts.speech.put(intent())
    await run_until_idle(parts, quick(baseline.B1))
    assert not [e for e in log if e[0] in ("move", "click")]
    assert any(e.get("reason") == "unknown_target" for _, e in events)


async def test_click_xy_goes_from_picture_pixels_to_the_screen():
    parts, log, events = make(["click_xy 640 360\n", "done\n"])
    parse_line = parts.parse_line
    parts.parse_line = lambda line: (
        NS(verb="click_xy", args=(640, 360), target=None, line=line)
        if line.startswith("click_xy")
        else parse_line(line)
    )
    parts.speech.put(intent())
    await run_until_idle(parts, quick(baseline.B1))
    assert ("move", 1060, 590) in log
    waits = [e["encode_wait_ms"] for ev, e in events if ev == "call_start"]
    assert waits[0] >= 0 and waits[1] is None  # the follow-up call sends no picture


async def test_wait_asks_again_with_an_image_and_the_call_limit_holds():
    parts, log, _ = make(["wait\n"] * 5)
    parts.speech.put(intent())
    await run_until_idle(parts, replace(quick(baseline.B1), max_calls=3))
    assert [e[2] for e in log if e[0] == "call"] == [True, True, True]


async def test_b1_fast_takes_a_stable_text_after_the_short_wait():
    speech = Slot()
    speech.put(intent("STABLE", ago_ms=250))
    assert (await asyncio.wait_for(baseline.endpoint(speech, baseline.B1_FAST), 0.1)).text == "dismiss this"
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(baseline.endpoint(speech, baseline.B1), 0.05)


async def speak_during_first_call(parts, later):
    """Run B1; `later` arrives while the first answer is being read."""
    stream = parts.model.stream
    queued = [later]

    async def slow(request):
        if queued:
            parts.speech.put(queued.pop())
            await asyncio.sleep(0.02)
        async for chunk in stream(request):
            yield chunk

    parts.model.stream = slow
    parts.speech.put(intent(text="scroll down"))
    await run_until_idle(parts, quick(baseline.B1))


async def test_a_later_instruction_is_taken_up_before_the_next_step():
    parts, log, events = make(["scroll down\n", "scroll up\n", "done\n"])
    await speak_during_first_call(parts, intent(text="scroll up", rev=2, goal=2, relation="replaces"))
    calls = [e for e in log if e[0] == "call"]
    assert [(c[1], c[3]) for c in calls] == [(0, ()), (0, ()), (1, ("scroll up",))]
    assert [e for e in log if e[0] == "scroll"] == [("scroll", 0, 3), ("scroll", 0, -3)]
    assert [e[1]["gen"] for e in events if e[0] == "call_start"] == [1, 2, 3]


async def test_a_stop_word_ends_the_goal_without_a_call():
    parts, log, _ = make(["scroll down\n", "done\n"])
    await speak_during_first_call(parts, intent(text="cancel that", rev=2, goal=2, relation="cancels"))
    assert len([e for e in log if e[0] == "call"]) == 1


def private_until(parts, count):
    """The first `count` captures are not sendable (a window we may not use is in front)."""
    inner, seen = parts.capture, []

    async def capture():
        snapshot = await inner()
        seen.append(snapshot)
        if len(seen) <= count:
            snapshot = NS(**{**vars(snapshot), "sendable": False})
        return snapshot

    parts.capture = capture
    return seen


async def test_a_private_screen_is_waited_out_and_no_call_is_made_meanwhile():
    parts, log, events = make(["scroll down\n", "done\n"])
    private_until(parts, 3)
    parts.speech.put(intent(text="scroll down"))
    await run_until_idle(parts, quick(baseline.B1), idle_s=0.5)
    assert len([e for e in log if e[0] == "call"]) == 2
    assert not [e for e in events if e[0] == "goal_failed"]


@pytest.mark.parametrize("settings", [baseline.B0, baseline.B1])
async def test_a_screen_that_stays_private_fails_the_goal_as_the_agent_does(settings):
    parts, log, events = make(["done\n"])
    private_until(parts, 10**9)
    settings = replace(quick(settings), sendable_wait_ms=120, sendable_poll_ms=10)
    parts.speech.put(intent(text="scroll down"))
    await run_until_idle(parts, settings, idle_s=0.6)
    assert not [e for e in log if e[0] == "call"]
    failed = [e[1] for e in events if e[0] == "goal_failed"]
    assert [f["reason"] for f in failed] == ["screen is private"] and failed[0]["goal"] == 1


async def test_a_goal_that_has_made_a_call_waits_longer_than_for_its_first_call():
    parts, log, events = make(["scroll down\n", "done\n"])
    seen = private_until(parts, 0)
    inner = parts.capture

    async def capture():  # private from the second capture on
        snapshot = await inner()
        return snapshot if len(seen) <= 1 else NS(**{**vars(snapshot), "sendable": False})

    parts.capture = capture
    settings = replace(
        quick(baseline.B1), sendable_wait_ms=60, sendable_wait_running_ms=400, sendable_poll_ms=10
    )
    parts.speech.put(intent(text="scroll down"))
    started = time.monotonic()
    await run_until_idle(parts, settings, idle_s=0.9)
    failed = [e[1] for e in events if e[0] == "goal_failed"]
    assert len([e for e in log if e[0] == "call"]) == 1 and len(failed) == 1
    assert time.monotonic() - started >= 0.4
