"""A new sentence while a task runs puts the task aside; `none` brings it back."""

import asyncio

import pytest
from test_scheduler import Rig

QUESTION = "what time is it"


@pytest.fixture
async def rig():
    r = Rig()
    task = asyncio.create_task(r.scheduler.run())
    r.screen()
    yield r
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def outcomes(rig):
    return [
        e["outcome"] for ev, e in rig.events if ev == "guard" and e.get("outcome") in ("suspended", "resumed")
    ]


def asked(rig):
    return [r.instruction.removeprefix("Instruction: ") for r in rig.model.requests]


async def start_task(rig, text="click ok"):
    rig.say(text, goal=1)
    await rig.advance(0)
    assert rig.calls == 1


async def test_talk_during_a_call_then_none_resumes_the_task(rig):
    await start_task(rig)
    rig.say(QUESTION, goal=2)
    await rig.advance(300)
    assert asked(rig) == ["click ok", QUESTION] and rig.model.cancelled == 1
    await rig.answer("none\n")
    await rig.advance(300)
    assert asked(rig) == ["click ok", QUESTION, "click ok"]
    await rig.answer("click e1\ndone\n")
    assert [c.goal for c in rig.executor.commands] == [2]  # the number the executor knows
    assert outcomes(rig) == ["suspended", "resumed"] and not rig.scheduler.goal.active


async def test_history_is_kept_across_the_suspension(rig):
    await start_task(rig)
    await rig.answer("click e1\n")  # no done: the task goes on after the screen settles
    assert len(rig.executor.commands) == 1
    rig.say(QUESTION, goal=2)
    await rig.advance(300)
    await rig.answer("none\n")
    await rig.advance(300)
    assert asked(rig)[-1] == "click ok"
    assert "Already done:\nclick e1" in rig.model.requests[-1].context


async def test_another_instruction_ends_the_old_task(rig):
    await start_task(rig)
    rig.say("scroll down", goal=2)
    await rig.advance(300)
    await rig.answer("scroll down\ndone\n")
    await rig.advance(10_000)
    assert [c.verb for c in rig.executor.commands] == ["scroll"]
    assert rig.calls == 2 and outcomes(rig) == ["suspended"]


async def test_held_commands_are_not_replayed_on_resume(rig):
    rig.executor.outcomes = [("held", "intent not stable")]
    rig.say(state="SPEAKING", goal=1)
    await rig.advance(150)
    await rig.answer("click e1\n")
    await rig.advance(100)
    assert len(rig.executor.commands) == 1
    rig.say(QUESTION, goal=2)
    await rig.advance(300)
    await rig.answer("none\n")
    await rig.advance(300)
    assert len(rig.executor.commands) == 1 and rig.calls == 3  # the held one was dropped; a new call is asked
    await rig.answer("click e1\ndone\n")
    assert len(rig.executor.commands) == 2


async def test_two_sentences_in_a_row_keep_the_first_task_aside(rig):
    await start_task(rig)
    rig.say(QUESTION, goal=2)
    await rig.advance(300)
    rig.say("hmm well", goal=3)
    await rig.advance(300)
    assert asked(rig) == ["click ok", QUESTION, "hmm well"] and outcomes(rig) == ["suspended"]
    await rig.answer("none\n")
    await rig.advance(300)
    assert asked(rig)[-1] == "click ok" and outcomes(rig) == ["suspended", "resumed"]
    await rig.answer("click e1\ndone\n")
    assert len(rig.executor.commands) == 1


async def test_a_stop_while_suspended_ends_both(rig):
    await start_task(rig)
    rig.say(QUESTION, goal=2)
    await rig.advance(300)
    rig.say("stop", relation="cancels", goal=3)
    await rig.advance(20_000)
    assert rig.calls == 2 and not rig.scheduler.goal.active and rig.scheduler._suspended is None


async def test_a_correction_of_the_new_sentence_keeps_the_task_aside(rig):
    await start_task(rig)
    rig.say("scroll down", goal=2)
    await rig.advance(300)
    rig.say("scroll down no scroll up", relation="replaces", goal=3)
    await rig.advance(300)
    await rig.answer("scroll up\ndone\n")
    assert [c.args[0] for c in rig.executor.commands] == ["up"]
    await rig.advance(10_000)
    assert rig.calls == 3


async def test_an_unanswered_question_does_not_let_the_old_task_act(rig):
    await start_task(rig)
    rig.say(QUESTION, goal=2)
    await rig.advance(20_000)  # a call that waits for ever: the task stays aside
    assert rig.calls == 2 and outcomes(rig) == ["suspended"] and rig.executor.commands == []


async def test_a_long_sentence_does_not_start_the_count(rig):
    await start_task(rig)
    rig.say(QUESTION, goal=2, state="SPEAKING")
    await rig.advance(10_000)
    assert asked(rig) == ["click ok", QUESTION] and outcomes(rig) == ["suspended"]  # still being said


async def test_the_count_starts_when_nothing_is_asked_any_more(rig):
    await start_task(rig)
    rig.say(QUESTION, goal=2)
    await rig.advance(300)
    rig.scheduler.goal.active = False  # the question has no call pending and none in flight
    rig.scheduler._trigger = None
    rig.scheduler._stop_turn()
    rig.scheduler._wake.set()
    await rig.advance(4_900)
    assert rig.calls == 2
    await rig.advance(200)
    assert asked(rig)[-1] == "click ok" and outcomes(rig) == ["suspended", "resumed"]


async def test_a_question_that_fails_ends_both_tasks(rig):
    await start_task(rig)
    rig.say(QUESTION, goal=2)
    await rig.advance(300)
    await rig.answer("\n")  # nothing in the answer can be run
    await rig.advance(20_000)
    assert rig.calls == 2 and outcomes(rig) == ["suspended"] and rig.executor.commands == []
    assert [f for f in rig.failures() if f.startswith("suspended")] and not rig.scheduler.goal.active
    assert rig.scheduler._suspended is None


@pytest.mark.parametrize("answer", ["done\n", "wait\n"])
async def test_a_bare_done_or_wait_ends_the_old_task_for_good(rig, answer):
    await start_task(rig)
    rig.say(QUESTION, goal=2)
    await rig.advance(300)
    await rig.answer(answer)
    await rig.advance(20_000)
    assert rig.scheduler._suspended is None and outcomes(rig) == ["suspended"]
    assert "click ok" not in asked(rig)[2:] and rig.executor.commands == []


async def test_a_task_that_has_had_no_call_yet_is_suspended_with_its_own_text(rig):
    await start_task(rig, "scroll down")
    await rig.answer("done\n")  # the first goal is over
    rig.say("click ok", goal=2, state="SPEAKING")
    await rig.advance(50)
    assert rig.calls == 1  # goal 2 has not made a call
    rig.say(QUESTION, goal=3)
    await rig.advance(300)
    assert outcomes(rig) == ["suspended"]
    await rig.answer("none\n")
    await rig.advance(300)
    assert asked(rig)[-1] == "click ok"  # not the text of the earlier goal


async def test_a_task_that_is_over_is_not_suspended(rig):
    await start_task(rig)
    await rig.answer("click e1\ndone\n")
    rig.say(QUESTION, goal=2)
    await rig.advance(300)
    await rig.answer("none\n")
    await rig.advance(10_000)
    assert rig.calls == 2 and outcomes(rig) == []


async def test_an_open_confirmation_is_not_a_suspension(rig):
    rig.executor.outcomes = [("needs_confirm", "")]
    await start_task(rig, "click send")
    await rig.answer("click e1\n")
    assert rig.scheduler._pending is not None
    rig.say(QUESTION, goal=2)
    await rig.advance(300)
    assert outcomes(rig) == [] and rig.scheduler._pending is None
    await rig.answer("none\n")
    await rig.advance(10_000)
    assert rig.calls == 2
