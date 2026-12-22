import asyncio

import httpx
import pytest

from deskpilot.infer.client import ModelError
from deskpilot.infer.ledger import BudgetExceeded
from deskpilot.infer.prompt import SYSTEM, NotSendable, build_request
from deskpilot.infer.scheduler import MS, Config, Scheduler
from deskpilot.state import Element, FrameRef, Intent, Receipt, Rect, Slot, Snapshot


class FakeClock:
    def __init__(self):
        self.t = 10_000 * MS
        self.sleepers = []

    def now_ns(self):
        return self.t

    async def sleep(self, seconds):
        future = asyncio.get_running_loop().create_future()
        self.sleepers.append((self.t + round(seconds * 1e9), future))
        await future


class FakeModel:
    """Each call reads its chunks from its own queue; None ends the answer, an exception fails the call."""

    def __init__(self):
        self.requests = []
        self.queues = []
        self.answers = []  # used in order for calls that should answer at once
        self.open = 0
        self.max_open = 0
        self.cancelled = 0
        self.warmed = 0

    async def stream(self, req):
        queue = asyncio.Queue()
        self.requests.append(req)
        self.queues.append(queue)
        if self.answers:
            queue.put_nowait(self.answers.pop(0))
            queue.put_nowait(None)
        self.open += 1
        self.max_open = max(self.max_open, self.open)
        try:
            while (chunk := await queue.get()) is not None:
                if isinstance(chunk, Exception):
                    raise chunk
                yield chunk
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        finally:
            self.open -= 1

    async def warm(self, req):
        self.warmed += 1


class FakeExecutor:
    def __init__(self, clock):
        self.clock = clock
        self.commands = []
        self.cancels = []
        self.outcomes = []  # (outcome, reason) for the next submits; then "executed"

    async def submit(self, cmd):
        self.commands.append(cmd)
        outcome, reason = self.outcomes.pop(0) if self.outcomes else ("executed", "")
        return Receipt(cmd.id, outcome, reason, self.clock.now_ns())

    def cancel_before(self, gen):
        self.cancels.append(gen)


class Rig:
    def __init__(self, **config):
        config.setdefault("image", "always")  # the picture rule is tested on its own
        config.setdefault("regret_ms", 0)  # so is the time to change one's mind
        self.clock = FakeClock()
        self.model = FakeModel()
        self.executor = FakeExecutor(self.clock)
        self.intents = Slot()
        self.snapshots = Slot()
        self.events = []
        self.scheduler = Scheduler(
            self.intents,
            self.snapshots,
            self.model,
            self.executor,
            emit=lambda ev, t_ns=None, **extra: self.events.append((ev, extra)),
            config=Config(**config),
            clock=self.clock,
        )
        self.seq = 0
        self.rev = 0

    async def settle(self):
        for _ in range(5):
            await asyncio.sleep(0.002)  # long enough for the encoding thread

    async def advance(self, ms):
        end = self.clock.t + ms * MS
        await self.settle()
        while due := [s for s in self.clock.sleepers if s[0] <= end and not s[1].done()]:
            when, future = min(due, key=lambda s: s[0])
            self.clock.t = max(self.clock.t, when)
            future.set_result(None)
            await self.settle()
        self.clock.t = end
        await self.settle()

    def say(self, text="click ok", state="FINAL", relation="new", goal=1, bump=True, ready=False, onset=None):
        self.rev += bump
        now = self.clock.t
        self.intents.put(
            Intent(self.rev, goal, text, state, relation, now if onset is None else onset, now, ready)
        )

    def screen(self, settled=False, sendable=True):
        self.seq += 1
        ok = Element("e1", "fp", "cdp", "button", "OK", Rect(30, 60, 90, 30), True, False, "w")
        frame = FrameRef(1920, 1080, None, lambda raw: b"jpeg")
        self.snapshots.put(Snapshot(self.seq, self.clock.t, frame, (ok,), "w", "browser", settled, sendable))

    async def answer(self, *chunks, end=True):
        for chunk in chunks:
            self.model.queues[-1].put_nowait(chunk)
        if end:
            self.model.queues[-1].put_nowait(None)
        await self.settle()

    async def fail(self, error):
        self.model.queues[-1].put_nowait(error)
        await self.settle()

    def failures(self):
        return [extra["reason"] for ev, extra in self.events if ev == "goal_failed"]

    @property
    def calls(self):
        return len(self.model.requests)

    def triggers(self):
        return [extra["trigger"] for ev, extra in self.events if ev == "call_start"]


@pytest.fixture
async def rig(request):
    r = Rig(**getattr(request, "param", {}))
    task = asyncio.create_task(r.scheduler.run())
    r.screen()
    yield r
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def test_static_screen_for_60_s_then_an_instruction_still_executes(rig):
    await rig.advance(60_000)  # no new snapshot passes the change gate
    rig.say()
    await rig.advance(0)
    start = rig.clock.t
    await rig.advance(400)
    await rig.answer("click e1\n")
    (command,) = rig.executor.commands
    assert command.deadline_ns == start + 5000 * MS >= rig.clock.t


async def test_no_goal_means_no_calls(rig):
    for _ in range(20):
        rig.screen(settled=True)
        await rig.advance(1000)
    rig.say("", state="IDLE")
    await rig.advance(5000)
    rig.say("stop", relation="cancels", goal=2)
    await rig.advance(5000)
    assert rig.calls == 0


async def test_partial_waits_for_silence(rig):
    rig.say(state="SPEAKING")
    await rig.advance(149)
    assert rig.calls == 0
    await rig.advance(1)
    assert rig.calls == 1


async def test_sentence_with_continuous_voice_makes_one_call(rig):
    words = "open the drafts folder and search for budget".split()
    for n in range(1, len(words) + 1):
        for tick in range(8):  # a new partial every 320 ms, republished every 40 ms
            rig.say(" ".join(words[:n]), state="SPEAKING", relation="extends", bump=tick == 0)
            await rig.advance(40)
    assert rig.calls == 0
    rig.say(" ".join(words), bump=False)  # FINAL
    await rig.advance(0)
    assert rig.calls == 1


async def test_at_most_two_calls_before_final(rig):
    for text in ("open", "open the", "open the drafts", "open the drafts folder"):
        rig.say(text, state="SPEAKING", relation="extends")
        await rig.advance(400)  # a pause long enough to call
    assert rig.calls == 2
    rig.say("open the drafts folder", bump=False)
    await rig.advance(0)
    assert rig.calls == 3


async def test_stable_partial_calls_at_once(rig):
    rig.say(state="STABLE")
    await rig.advance(0)
    assert rig.calls == 1


async def test_rev_change_cancels_and_bumps_gen(rig):
    rig.say("open the")
    await rig.advance(0)
    await rig.answer("click e1", end=False)
    gen = rig.scheduler.gen
    rig.say("open the drafts", relation="extends")
    await rig.advance(0)
    assert rig.model.cancelled == 1
    assert rig.scheduler.gen > gen and rig.executor.cancels[-1] > gen
    assert rig.executor.commands == []  # the half line died with its call
    await rig.advance(250)
    assert rig.calls == 2 and rig.model.max_open == 1
    await rig.answer("click e1\n")
    assert rig.executor.commands[0].gen == rig.scheduler.gen
    assert rig.executor.commands[0].gen > rig.executor.cancels[-1]


async def test_calls_are_at_least_250_ms_apart(rig):
    rig.say("a")
    await rig.advance(0)
    rig.say("a b")
    await rig.advance(249)
    assert rig.calls == 1
    await rig.advance(1)
    assert rig.calls == 2


async def test_frame_change_never_cancels(rig):
    rig.say()
    await rig.advance(0)
    for _ in range(20):
        rig.screen()
        await rig.advance(100)
    assert rig.calls == 1 and rig.model.cancelled == 0
    await rig.answer("click e1\n")
    assert [c.verb for c in rig.executor.commands] == ["click"]
    assert rig.executor.commands[0].seq == 1  # the snapshot the model saw


async def test_constantly_changing_screen_still_acts(rig):
    rig.model.answers = ["click e1\n"] * 4
    rig.say()
    for _ in range(20):
        rig.screen(settled=False)
        await rig.advance(100)
    assert len(rig.executor.commands) == 4
    assert rig.triggers() == ["a", "b", "b", "b", "b"]  # the fifth is still unanswered


async def test_next_step_when_the_screen_settles(rig):
    rig.say()
    await rig.advance(0)
    await rig.answer("click e1\n")
    await rig.advance(260)
    assert rig.calls == 1
    rig.screen(settled=True)
    await rig.advance(0)
    assert rig.calls == 2
    request = rig.model.requests[-1]
    assert 'click e1  (button "OK")' in request.context  # history
    assert request.image is None  # follow-up with a usable element list
    assert rig.model.requests[0].image == b"jpeg"
    assert 'e1 button "OK" 20,40,60,20' in request.context


async def test_commands_run_before_the_answer_ends(rig):
    rig.say()
    await rig.advance(0)
    await rig.answer("click ", "e1\nty", end=False)
    assert [c.verb for c in rig.executor.commands] == ["click"]
    await rig.answer('pe e1 "x"\n')
    assert [c.verb for c in rig.executor.commands] == ["click", "type"]


async def test_cut_off_line_is_discarded(rig):
    rig.say()
    await rig.advance(0)
    await rig.answer("click e1\nclick e1")
    assert len(rig.executor.commands) == 1


async def test_done_ends_the_goal(rig):
    rig.say()
    await rig.advance(0)
    await rig.answer("click e1\ndone\n")
    rig.screen(settled=True)
    await rig.advance(5000)
    assert rig.calls == 1 and len(rig.executor.commands) == 1


async def test_wait_calls_again_after_2_s_with_the_image(rig):
    rig.say()
    await rig.advance(0)
    await rig.answer("wait\n")
    await rig.advance(1999)
    assert rig.calls == 1
    await rig.advance(1)
    assert rig.calls == 2 and rig.model.requests[-1].image == b"jpeg"
    assert rig.triggers() == ["a", "d"]


@pytest.mark.parametrize(("reason", "image"), [("gone", None), ("patch_mismatch", b"jpeg")])
async def test_target_drop_discards_the_rest_and_recalls(rig, reason, image):
    rig.executor.outcomes = [("dropped", reason)]
    rig.say()
    await rig.advance(0)
    await rig.answer("click e1\nclick e1\n")
    await rig.advance(250)
    assert len(rig.executor.commands) == 1 and rig.calls == 2
    assert rig.triggers() == ["a", "c"]
    assert rig.model.requests[-1].image == image


async def test_user_takeover_pauses_the_goal(rig):
    rig.executor.outcomes = [("dropped", "user_override")]
    rig.say()
    await rig.advance(0)
    await rig.answer("click e1\n")
    rig.screen(settled=True)
    await rig.advance(5000)
    assert rig.calls == 1


async def test_held_command_is_resubmitted_when_the_intent_settles(rig):
    rig.executor.outcomes = [("held", "intent not stable")]
    rig.say(state="SPEAKING")
    await rig.advance(150)
    await rig.answer("click e1\n")
    await rig.advance(1000)
    assert len(rig.executor.commands) == 1
    rig.say(state="STABLE", bump=False)
    await rig.advance(0)
    assert [c.id for c in rig.executor.commands] == [1, 1]


async def test_held_command_is_forgotten_on_a_new_rev(rig):
    rig.executor.outcomes = [("held", "intent not stable")]
    rig.say(state="SPEAKING")
    await rig.advance(150)
    await rig.answer("click e1\n")
    rig.say("click cancel", relation="replaces", goal=2)
    await rig.advance(300)
    assert len(rig.executor.commands) == 1 and rig.calls == 2
    assert "Already done" not in rig.model.requests[-1].context


@pytest.mark.parametrize("rig", [{"max_calls_per_goal": 3}], indirect=True)
async def test_call_limit_per_goal(rig):
    rig.model.answers = ["click e1\n"] * 10
    rig.say()
    await rig.advance(10_000)
    assert rig.calls == 3 and rig.failures() == ["goal_limit"]


async def test_time_limit_per_goal(rig):
    rig.say()
    await rig.advance(0)
    await rig.answer("wait\n")
    rig.clock.t += 60_000 * MS
    await rig.advance(5000)
    assert rig.calls == 1


@pytest.mark.parametrize("rig", [{"warmup": True}], indirect=True)
async def test_warm_up_at_most_once_per_2_s(rig):
    for onset in range(3):
        rig.say(f"word {onset}", state="SPEAKING")
        await rig.advance(500)
    assert rig.model.warmed == 1


async def test_warm_up_is_off_by_default(rig):
    rig.say(state="SPEAKING")
    await rig.advance(500)
    assert rig.model.warmed == 0


@pytest.mark.parametrize("rig", [{"text_when_limited": False}], indirect=True)
async def test_failed_call_is_retried_once_after_retry_after(rig):
    rig.say()
    await rig.advance(0)
    await rig.fail(ModelError(429, "slow down", retry_after_s=2))
    await rig.advance(1999)
    assert rig.calls == 1 and rig.failures() == []
    await rig.advance(1)
    assert rig.calls == 2 and rig.triggers() == ["a", "e"]
    assert rig.model.requests[-1].image == b"jpeg"  # the first one never got through
    await rig.fail(ModelError(503, "down"))
    await rig.advance(10_000)
    assert rig.calls == 2
    assert rig.failures() == ["model call failed with HTTP 503: down"]


async def test_network_failure_is_retried(rig):
    rig.say()
    await rig.advance(0)
    await rig.fail(httpx.ConnectError("no route"))
    await rig.advance(250)
    await rig.answer("click e1\n")
    assert len(rig.executor.commands) == 1 and rig.failures() == []


@pytest.mark.parametrize(
    "error",
    [BudgetExceeded("day limit", 3600), ModelError(429, "slow down", 30), ModelError(401, "bad key")],
)
@pytest.mark.parametrize("rig", [{"text_when_limited": False}], indirect=True)
async def test_failure_not_worth_retrying_ends_the_goal(rig, error):
    rig.say()
    await rig.advance(0)
    await rig.fail(error)
    await rig.advance(10_000)
    assert rig.calls == 1 and len(rig.failures()) == 1


async def test_failure_after_a_command_ran_goes_on_to_the_next_step(rig):
    rig.say()
    await rig.advance(0)
    await rig.answer("click e1\n", end=False)
    await rig.fail(ModelError(503, "down"))
    await rig.advance(400)
    assert rig.triggers() == ["a", "b"] and rig.failures() == []


async def test_late_drop_recalls_once(rig):
    rig.executor.outcomes = [("dropped", "late")] * 2
    rig.model.answers = ["click e1\n"] * 3
    rig.say()
    await rig.advance(10_000)
    assert rig.triggers() == ["a", "e"] and rig.failures() == ["late"]


@pytest.mark.parametrize(("answer", "reason"), [("Sure, clicking it.\n", "unparseable"), ("", "no_commands")])
async def test_answer_with_nothing_to_run_ends_the_goal(rig, answer, reason):
    rig.say()
    await rig.advance(0)
    await rig.answer(answer)
    await rig.advance(10_000)
    assert rig.calls == 1 and rig.failures() == [reason]


def private(rig):
    return [extra["reason"] for ev, extra in rig.events if ev == "goal_failed"]


def test_no_request_can_be_built_from_a_private_snapshot():
    rig = Rig()
    rig.screen(sendable=False)
    for image in (b"jpeg", None):
        with pytest.raises(NotSendable):
            build_request(rig.snapshots.get(), "click ok", [], image)


async def test_private_screen_is_never_encoded_or_sent_and_fails_the_goal_after_2s(rig):
    encoded = []
    frame = FrameRef(1920, 1080, None, lambda raw: encoded.append(1) or b"jpeg")
    rig.snapshots.put(Snapshot(1, rig.clock.t, frame, (), "w", "browser", True))
    rig.say()
    await rig.advance(1900)
    assert not private(rig)
    await rig.advance(200)
    assert private(rig) == ["screen is private"]
    assert not rig.model.requests and not encoded


async def test_a_running_goal_waits_10s_for_a_window_we_may_use_and_sends_nothing_meanwhile(rig):
    rig.screen(settled=True)
    rig.say()
    await rig.advance(10)
    await rig.answer("scroll down 1\n", end=True)
    assert rig.calls == 1 and not private(rig)
    rig.screen(sendable=False)  # a dialog of another program takes the focus
    await rig.advance(9000)
    assert not private(rig) and rig.calls == 1
    await rig.advance(1500)
    assert private(rig) == ["screen is private"]
    assert rig.calls == 1


async def test_a_running_goal_goes_on_when_the_window_comes_back(rig):
    rig.screen(settled=True)
    rig.say()
    await rig.advance(10)
    await rig.answer("scroll down 1\n", end=True)
    rig.screen(sendable=False)
    await rig.advance(6000)
    rig.screen(settled=True)
    await rig.advance(500)
    assert not private(rig) and rig.calls == 2
    assert all(r.image is None or r.image == b"jpeg" for r in rig.model.requests)


async def test_call_starts_when_the_screen_becomes_sendable_in_time(rig):
    rig.screen(sendable=False)
    rig.say()
    await rig.advance(1000)
    assert not rig.model.requests
    rig.screen()
    await rig.advance(10)
    assert len(rig.model.requests) == 1


async def test_a_desktop_element_id_with_an_a_is_clicked(rig):
    frame = FrameRef(1920, 1080, None, lambda raw: b"jpeg")
    ok = Element("a3", "fp", "atspi", "push button", "OK", Rect(30, 60, 90, 30), True, False, "w")
    rig.snapshots.put(Snapshot(1, rig.clock.t, frame, (ok,), "w", "desktop", True, True))
    rig.model.answers = ["dblclick a3\ndone\n"]
    rig.say("double click ok")
    await rig.advance(10)
    assert [(c.verb, c.target) for c in rig.executor.commands] == [("dblclick", "a3")]


async def test_click_xy_is_placed_inside_the_captured_window(rig):
    frame = FrameRef(640, 480, None, lambda raw: b"jpeg", x=100, y=50)
    rig.snapshots.put(Snapshot(1, rig.clock.t, frame, (), "w", "browser", True, True))
    rig.model.answers = ["click_xy 640 360\ndone\n"]
    rig.say()
    await rig.advance(10)
    assert rig.executor.commands[0].args == (420, 290)


class Encodes:
    """Snapshots whose encodes are recorded."""

    def __init__(self, rig):
        self.rig = rig
        self.done = []

    def screen(self, settled=True, sendable=True):
        self.rig.seq += 1
        seq = self.rig.seq
        frame = FrameRef(1920, 1080, None, lambda raw: self.done.append(seq) or b"jpeg")
        ok = Element("e1", "fp", "cdp", "button", "OK", Rect(30, 60, 90, 30), True, False, "w")
        snapshot = Snapshot(seq, self.rig.clock.t, frame, (ok,), "w", "browser", settled, sendable)
        self.rig.snapshots.put(snapshot)
        return seq


async def test_nothing_is_encoded_while_nobody_speaks_and_no_goal_is_active(rig):
    encodes = Encodes(rig)
    encodes.screen()
    await rig.advance(1000)
    assert not encodes.done


async def test_picture_is_encoded_while_speaking_and_reused_by_the_call(rig):
    encodes = Encodes(rig)
    first = encodes.screen(settled=False)
    rig.say("click", state="SPEAKING")
    await rig.advance(0)
    assert encodes.done == [first] and not rig.model.requests
    rig.say("click ok", state="FINAL", relation="extends")
    await rig.advance(0)
    assert rig.model.requests[0].image == b"jpeg" and encodes.done == [first]
    (start,) = [extra for ev, extra in rig.events if ev == "call_start"]
    assert start["encode_wait_ms"] == 0


@pytest.mark.parametrize("rig", [{"silence_ms": 60_000}], indirect=True)  # no call
async def test_encodes_ahead_follow_settled_screens_at_most_4_per_second(rig):
    encodes = Encodes(rig)
    encodes.screen()
    rig.say("click", state="SPEAKING")
    await rig.advance(0)
    encodes.screen(settled=False)  # moving: not worth it
    await rig.advance(300)
    assert len(encodes.done) == 1
    second = encodes.screen()
    await rig.advance(0)
    assert encodes.done[-1] == second
    encodes.screen()
    newest = encodes.screen()
    await rig.advance(200)
    assert encodes.done[-1] == second  # too soon
    await rig.advance(100)
    assert encodes.done[-1] == newest and len(encodes.done) == 3


async def test_private_snapshot_is_not_encoded_ahead(rig):
    encodes = Encodes(rig)
    encodes.screen(sendable=False)
    rig.say("click", state="SPEAKING")
    await rig.advance(1000)
    assert not encodes.done


def test_the_model_is_told_to_open_a_container_when_the_target_is_not_listed():
    assert "If the target is not listed, open the item most likely to contain it" in SYSTEM
    assert "leave out done" in SYSTEM and "answer none only when the instruction is not meant" in SYSTEM


async def test_call_start_lists_the_ids_it_was_given_and_no_names(rig):
    rig.say()
    await rig.advance(0)
    (start,) = [extra for ev, extra in rig.events if ev == "call_start"]
    assert start["listed"] == ["e1"] and start["listed_count"] == 1


async def test_two_steps_are_followed_when_the_target_is_inside_what_was_opened(rig):
    rig.say("open the reports folder")
    await rig.advance(0)
    await rig.answer("dblclick e1\n")  # the container, without done
    await rig.advance(260)
    rig.screen(settled=True)
    await rig.advance(0)
    assert rig.calls == 2 and rig.triggers() == ["a", "b"]
    assert 'dblclick e1  (button "OK")' in rig.model.requests[-1].context
    await rig.answer("dblclick e1\ndone\n")
    assert [c.verb for c in rig.executor.commands] == ["dblclick", "dblclick"]
    assert not rig.scheduler.goal.active


def test_the_model_is_told_to_follow_a_speakers_last_correction():
    assert "corrects or cancels themselves within the instruction, follow only the last thing" in SYSTEM
    assert "If that last thing is to cancel, answer none." in SYSTEM


@pytest.mark.parametrize("error", [BudgetExceeded("tokens per minute", 20), ModelError(429, "slow", 20)])
async def test_a_picture_over_the_limit_is_left_out_and_the_call_sent_at_once(rig, error):
    rig.say()
    await rig.advance(0)
    await rig.fail(error)
    await rig.advance(0)
    assert [r.image for r in rig.model.requests] == [b"jpeg", None]
    starts = [extra for ev, extra in rig.events if ev == "call_start"]
    assert [(e["mode"], e["fallback"]) for e in starts] == [("image", None), ("text", "rate_limit")]
    await rig.answer("click e1\ndone\n")
    assert len(rig.executor.commands) == 1 and rig.failures() == []


@pytest.mark.parametrize("rig", [{"text_when_limited": False}], indirect=True)
async def test_with_the_fallback_off_the_limit_is_waited_out_and_shown(rig):
    rig.say()
    await rig.advance(0)
    await rig.fail(BudgetExceeded("tokens per minute", 20))
    await rig.advance(19_000)
    assert rig.calls == 1
    assert [e["wait_s"] for ev, e in rig.events if e.get("outcome") == "waiting"] == [20]
    await rig.advance(1_100)
    assert [r.image for r in rig.model.requests] == [b"jpeg", b"jpeg"] and rig.failures() == []


async def test_a_follow_up_that_only_repeats_the_scroll_is_not_run(rig):
    rig.say("Scroll down.")
    await rig.advance(0)
    await rig.answer("scroll down\n")
    await rig.advance(400)
    await rig.answer("scroll down\ndone\n")
    await rig.advance(5_000)
    assert [c.verb for c in rig.executor.commands] == ["scroll"] and rig.calls == 2
    assert rig.failures() == []
    assert [e["reason"] for ev, e in rig.events if ev == "guard"] == ["repeated_scroll"]


@pytest.mark.parametrize(
    ("said", "second"),
    [
        ("Scroll down to the reviews.", "scroll down"),
        ("Scroll down twice.", "scroll down"),
        ("Scroll down.", "scroll up"),
    ],
)
async def test_other_follow_up_scrolls_still_run(rig, said, second):
    rig.say(said)
    await rig.advance(0)
    await rig.answer("scroll down\n")
    await rig.advance(400)
    await rig.answer(second + "\ndone\n")
    assert len(rig.executor.commands) == 2


async def test_two_scrolls_in_one_answer_both_run(rig):
    rig.say("Scroll down.")
    await rig.advance(0)
    await rig.answer("scroll down\nscroll down\ndone\n")
    assert len(rig.executor.commands) == 2


async def test_a_point_from_a_call_without_its_picture_is_not_clicked(rig):
    rig.say()
    await rig.advance(0)
    await rig.fail(BudgetExceeded("tokens per minute", 20))
    await rig.advance(0)
    await rig.answer("click_xy 10 10\ndone\n")
    assert rig.executor.commands == []


def test_the_prompt_has_examples_and_no_placeholders():
    assert "click e12" in SYSTEM and "exactly as listed" in SYSTEM and "<" not in SYSTEM


async def test_ready_partial_calls_at_once_and_keeps_the_call_at_stable(rig):
    rig.say("scroll down", state="SPEAKING", ready=True)
    await rig.advance(0)
    assert rig.triggers() == ["early"]
    await rig.answer("scroll down\ndone\n")
    await rig.advance(100)
    assert rig.executor.commands == [] and rig.scheduler.goal.active
    rig.say("scroll down", state="STABLE", bump=False)
    await rig.advance(0)
    assert [c.args[0] for c in rig.executor.commands] == ["down"]
    assert rig.calls == 1 and rig.scheduler.wasted_calls == 0 and not rig.scheduler.goal.active


@pytest.mark.parametrize("finished", [True, False])
async def test_correction_after_a_ready_partial_scrolls_only_the_corrected_way(rig, finished):
    rig.say("scroll down", state="SPEAKING", ready=True)
    await rig.advance(0)
    await rig.answer("scroll down\ndone\n", end=finished)
    await rig.advance(300)
    rig.say("scroll down no scroll up", state="STABLE", relation="replaces", goal=2)
    await rig.advance(0)
    assert rig.calls == 2
    await rig.answer("scroll up\ndone\n")
    assert [c.args[0] for c in rig.executor.commands] == ["up"]
    assert rig.scheduler.wasted_calls == 1
    assert [e["outcome"] for ev, e in rig.events if ev == "guard"] == ["wasted"]


@pytest.mark.parametrize("rig", [{"early_start": False}], indirect=True)
async def test_with_early_start_off_ready_changes_nothing(rig):
    rig.say("scroll down", state="SPEAKING", ready=True)
    await rig.advance(149)
    assert rig.calls == 0
    await rig.advance(1)
    assert rig.triggers() == ["a"]
    await rig.answer("scroll down\ndone\n")
    assert [c.args[0] for c in rig.executor.commands] == ["down"]  # a scroll does not wait


async def test_new_case_and_punctuation_keep_the_call(rig):
    rig.say("click ok", state="STABLE")
    await rig.advance(0)
    rig.say("Click OK.", bump=False)  # FINAL, spelled differently, same rev
    await rig.advance(0)
    await rig.answer("click e1\ndone\n")
    assert rig.calls == 1 and len(rig.executor.commands) == 1
    assert rig.scheduler.wasted_calls == 0


async def test_one_early_call_per_utterance_and_the_other_is_kept_for_stable(rig):
    onset = rig.clock.t
    rig.say("open the", state="SPEAKING", ready=True, onset=onset)
    await rig.advance(300)
    rig.say("open the drafts", state="SPEAKING", relation="extends", ready=True, onset=onset)
    await rig.advance(1000)  # neither `ready` nor silence spends the second call
    assert rig.triggers() == ["early"]
    rig.say("open the drafts", state="STABLE", bump=False, onset=onset)
    await rig.advance(0)
    assert rig.triggers() == ["early", "a"]
    assert rig.scheduler.wasted_calls == 1


async def test_a_ready_partial_does_not_take_the_last_call_before_final(rig):
    onset = rig.clock.t
    rig.say("open", state="SPEAKING", onset=onset)
    await rig.advance(400)  # called on silence
    rig.say("open the drafts", state="SPEAKING", relation="extends", ready=True, onset=onset)
    await rig.advance(0)
    assert rig.triggers() == ["a"]


async def _ask(rig):
    rig.executor.outcomes = [("needs_confirm", "irreversible")]
    rig.say("click send")
    await rig.advance(0)
    await rig.answer("click e1\n")
    await rig.advance(1000)


async def test_a_ready_guess_does_not_drop_the_question(rig):
    await _ask(rig)
    rig.say("the", state="SPEAKING", goal=2, ready=True)
    await rig.advance(500)
    rig.say("", state="IDLE", goal=2)  # the whole transcript did not bear it out
    await rig.advance(500)
    assert rig.calls == 1 and len(rig.executor.commands) == 1
    rig.say("yes", goal=3)
    await rig.advance(0)
    assert [c.confirmed for c in rig.executor.commands] == [False, True]


async def test_a_ready_yes_confirms_only_once_the_utterance_is_final(rig):
    await _ask(rig)
    onset = rig.clock.t
    rig.say("yes", state="SPEAKING", goal=2, ready=True, onset=onset)
    await rig.advance(500)
    rig.say("yes", state="STABLE", goal=2, bump=False, onset=onset)
    await rig.advance(500)
    assert len(rig.executor.commands) == 1 and rig.calls == 1
    rig.say("yes", goal=2, bump=False, onset=onset)
    await rig.advance(0)
    assert [c.confirmed for c in rig.executor.commands] == [False, True] and rig.calls == 1
