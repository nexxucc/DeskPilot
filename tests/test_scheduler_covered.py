"""A covered or disabled target is watched locally and the model is asked again once it can be used."""

import asyncio

import pytest
from test_scheduler import Rig

from deskpilot.state import Located, Rect


class FakeElements:
    def __init__(self):
        self.status = "covered"
        self.looks = 0

    async def locate(self, element):
        self.looks += 1
        return Located(self.status, Rect(30, 60, 90, 30) if self.status in ("same", "moved") else None)


@pytest.fixture
async def rig(request):
    r = Rig()
    r.elements = FakeElements()
    r.scheduler.elements = None if getattr(request, "param", "") == "none" else r.elements
    task = asyncio.create_task(r.scheduler.run())
    r.screen()
    yield r
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def blocked_click(rig, reason="covered"):
    rig.executor.outcomes = [("dropped", reason)]
    rig.say()
    await rig.advance(0)
    await rig.answer("click e1\n")


async def watched_click(rig, reason="covered", answer="wait\n"):
    """The click is dropped, the model is asked at once and has nothing to do: the target is watched."""
    await blocked_click(rig, reason)
    await rig.advance(300)
    assert rig.calls == 2 and rig.triggers() == ["a", "c"]
    await rig.answer(answer)


@pytest.mark.parametrize("reason", ["covered", "disabled"])
async def test_nothing_is_asked_while_the_target_stays_blocked(rig, reason):
    await watched_click(rig, reason)
    await rig.advance(9_000)
    assert rig.calls == 2 and rig.elements.looks >= 50 and rig.scheduler.goal.active


async def test_asked_again_once_it_can_be_reached_and_the_screen_has_settled(rig):
    await watched_click(rig)
    await rig.advance(1_000)
    rig.elements.status = "same"
    await rig.advance(300)
    assert rig.calls == 2  # reachable, but the screen is still moving
    rig.screen(settled=True)
    await rig.advance(150)
    assert rig.calls == 3 and rig.triggers() == ["a", "c", "w"]
    await rig.answer("click e1\ndone\n")
    assert len(rig.executor.commands) == 2 and not rig.scheduler.goal.active


async def test_the_screen_that_never_settles_is_waited_for_400_ms(rig):
    await watched_click(rig)
    rig.elements.status = "moved"
    await rig.advance(150)
    await rig.advance(400)
    assert rig.triggers() == ["a", "c", "w"]


async def test_after_10_s_the_model_is_asked_anyway(rig):
    await watched_click(rig)
    await rig.advance(9_900)
    assert rig.calls == 2
    await rig.advance(100)
    assert rig.triggers() == ["a", "c", "w"]


async def test_a_vanished_target_is_left_to_the_model(rig):
    await watched_click(rig)
    rig.elements.status = "gone"
    await rig.advance(600)
    assert rig.triggers() == ["a", "c", "w"]


@pytest.mark.parametrize("answer", ["wait\n", "done\n", "none\n"])
async def test_nothing_to_do_right_after_the_drop_starts_the_watch(rig, answer):
    await watched_click(rig, answer=answer)
    assert rig.scheduler._trigger == "w" and rig.scheduler.goal.active
    rig.elements.status = "same"
    await rig.advance(150)
    rig.screen(settled=True)
    await rig.advance(150)
    assert rig.calls == 3 and rig.triggers() == ["a", "c", "w"]
    await rig.answer("click e1\ndone\n")
    assert len(rig.executor.commands) == 2 and not rig.scheduler.goal.active


async def test_the_model_is_asked_at_once_with_the_command_noted_as_not_done(rig):
    await blocked_click(rig)
    await rig.advance(300)
    assert rig.triggers() == ["a", "c"]
    assert "(not done: target covered)" in rig.model.requests[1].context


async def test_a_click_that_closes_the_cover_is_not_a_watch(rig):
    await blocked_click(rig)
    await rig.advance(300)
    await rig.answer("click e1\ndone\n")  # the answer to the second call does something
    assert rig.triggers() == ["a", "c"] and not rig.scheduler.goal.active
    assert rig.scheduler._watch_task is None


async def test_done_after_an_executed_command_still_ends_the_task(rig):
    await watched_click(rig)
    rig.elements.status = "same"
    await rig.advance(150)
    rig.screen(settled=True)
    await rig.advance(150)
    await rig.answer("click e1\ndone\n")
    assert not rig.scheduler.goal.active and rig.calls == 3


async def test_at_most_two_watches_per_goal(rig):
    await blocked_click(rig)
    rig.scheduler.goal.watches = 2
    await rig.advance(300)
    await rig.answer("done\n")  # nothing to do, but nothing was done: not a watch, a wait
    assert rig.scheduler._trigger == "d" and rig.scheduler.goal.active
    assert rig.scheduler._watch_task is None


@pytest.mark.parametrize("rig", ["none"], indirect=True)
async def test_without_a_provider_the_model_is_asked_at_once(rig):
    await watched_click(rig)
    await rig.advance(300)
    assert rig.triggers() == ["a", "c"]


async def test_a_new_sentence_ends_the_watch(rig):
    await watched_click(rig)
    await rig.advance(500)
    rig.say("click cancel", relation="replaces", goal=2)
    await rig.advance(300)
    looks = rig.elements.looks
    await rig.advance(2_000)
    assert rig.elements.looks == looks and rig.calls == 3


async def test_the_screen_settles_before_the_target_can_be_reached_again(rig):
    """The cover leaves and the screen is still before the next local look: asked 400 ms after that look."""
    await watched_click(rig)
    rig.screen(settled=True, sendable=False)  # the covering window has the focus
    await rig.advance(1_500)
    rig.screen(settled=True)  # our window is back and still, but the look still says covered
    await rig.advance(200)
    assert rig.calls == 2
    rig.elements.status = "same"
    await rig.advance(150)
    assert rig.calls == 2  # the settled screen is older than the look: wait 400 ms
    await rig.advance(400)
    assert rig.triggers() == ["a", "c", "w"] and not rig.failures()


async def test_each_change_of_the_watched_status_is_traced_once(rig):
    await watched_click(rig)
    await rig.advance(1_000)
    rig.elements.status = "same"
    await rig.advance(150)
    seen = [extra["status"] for ev, extra in rig.events if ev == "watch"]
    assert seen == ["covered", "same"]
    assert all(extra["target"] == "e1" for ev, extra in rig.events if ev == "watch")


async def test_a_trace_that_refuses_the_watch_event_does_not_end_the_watch(rig):
    """The recorder rejects event names it does not know: the poll must go on and the model be asked."""
    seen = rig.scheduler.emit

    def strict(ev, **extra):
        if ev == "watch":
            raise ValueError("unknown event")
        return seen(ev, **extra)

    rig.scheduler.emit = strict
    await watched_click(rig)
    await rig.advance(1_000)
    rig.elements.status = "same"
    await rig.advance(150)
    rig.screen(settled=True)
    await rig.advance(150)
    assert rig.triggers() == ["a", "c", "w"]


async def test_a_watch_that_dies_is_traced_and_treated_as_timed_out(rig):
    async def broken(element):
        raise RuntimeError("boom")

    rig.scheduler._poll = broken
    await watched_click(rig)
    await rig.advance(150)
    rig.screen(settled=True)
    await rig.advance(500)
    failed = [extra for ev, extra in rig.events if ev == "task_failed"]
    assert failed == [{"task": "watch", "error": "RuntimeError"}]
    assert rig.triggers() == ["a", "c", "w"]  # the model is asked, not left waiting for 10 s


async def test_a_task_failure_is_traced_even_if_the_trace_refuses_the_event(rig):
    async def broken(element):
        raise RuntimeError("boom")

    seen = rig.scheduler.emit

    def strict(ev, **extra):
        if ev in ("task_failed", "watch"):
            raise ValueError("unknown event")
        return seen(ev, **extra)

    rig.scheduler.emit = strict
    rig.scheduler._poll = broken
    await watched_click(rig)
    await rig.advance(150)
    rig.screen(settled=True)
    await rig.advance(500)
    assert rig.triggers() == ["a", "c", "w"]


async def test_a_cover_that_stays_3_s_costs_at_most_3_calls(rig):
    """Asked again at once for the first drop of a target only; the second drop goes straight to the watch."""
    rig.executor.outcomes = [("dropped", "covered")] * 2  # the click is dropped twice, then it works
    rig.say()
    await rig.advance(0)
    await rig.answer("click e1\n")
    await rig.advance(300)
    assert rig.triggers() == ["a", "c"]
    await rig.answer("click e1\n")  # the model tries again: covered again
    await rig.advance(300)
    assert rig.triggers() == ["a", "c"] and rig.scheduler._trigger == "w"  # no third call yet
    await rig.advance(2_000)
    assert rig.calls == 2
    rig.elements.status = "same"
    await rig.advance(150)
    rig.screen(settled=True)
    await rig.advance(150)
    assert rig.triggers() == ["a", "c", "w"]
    await rig.answer("click e1\ndone\n")
    assert rig.calls == 3 and not rig.scheduler.goal.active
    assert rig.executor.commands[-1].verb == "click" and len(rig.executor.commands) == 3


@pytest.mark.parametrize("rig", ["none"], indirect=True)
async def test_drops_with_nothing_run_ask_twice_then_wait_for_a_new_screen(rig):
    """Live trace: every click dropped 'gone' on an unchanged screen asked again at once, 9 calls in 4 s."""
    rig.executor.outcomes = [("dropped", "gone")] * 6
    rig.say()
    await rig.advance(0)
    await rig.answer("click e1\n")
    for _ in range(2):  # two immediate re-asks
        await rig.advance(300)
        await rig.answer("click e1\n")
    await rig.advance(300)
    assert rig.triggers() == ["a", "c", "c"] and rig.scheduler._trigger == "r"
    await rig.advance(9_000)  # the screen does not change: nothing is asked
    assert rig.calls == 3
    rig.screen(settled=True)  # a new settled snapshot
    await rig.advance(150)
    assert rig.triggers() == ["a", "c", "c", "r"]
    await rig.answer("click e1\n")  # dropped again: back to waiting, not to another call
    await rig.advance(5_000)
    assert rig.calls == 4 and rig.scheduler._trigger == "r"


@pytest.mark.parametrize("rig", ["none"], indirect=True)
async def test_the_fallback_after_10_s_asks_again_without_a_new_screen(rig):
    rig.executor.outcomes = [("dropped", "gone")] * 3
    rig.say()
    await rig.advance(0)
    await rig.answer("click e1\n")
    for _ in range(2):
        await rig.advance(300)
        await rig.answer("click e1\n")
    await rig.advance(9_800)
    assert rig.calls == 3
    await rig.advance(400)
    assert rig.calls == 4


@pytest.mark.parametrize("rig", ["none"], indirect=True)
async def test_a_command_that_runs_gives_the_re_asks_back(rig):
    rig.executor.outcomes = [("dropped", "gone")] * 2 + [("executed", "")] + [("dropped", "gone")] * 2
    rig.say()
    await rig.advance(0)
    await rig.answer("click e1\n")
    await rig.advance(300)
    await rig.answer("click e1\n")
    await rig.advance(300)
    await rig.answer("click e1\n")  # runs
    await rig.advance(500)
    await rig.answer("click e1\n")
    await rig.advance(300)
    assert rig.scheduler._trigger != "r"
