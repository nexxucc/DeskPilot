"""A normal command waits until regret_ms after the last speech, counted from the speech not the call."""

import asyncio

import pytest
from test_scheduler import Rig


@pytest.fixture
async def rig(request):
    r = Rig(**{"regret_ms": 550, **getattr(request, "param", {})})
    task = asyncio.create_task(r.scheduler.run())
    r.screen()
    yield r
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def waiting(rig):
    return [e for ev, e in rig.events if ev == "guard" and e.get("reason") == "regret"]


async def test_a_click_is_held_until_550_ms_after_the_last_speech(rig):
    rig.say()  # the speech ended now
    await rig.advance(0)
    await rig.answer("click e1\ndone\n")
    await rig.advance(540)
    assert rig.executor.commands == [] and len(waiting(rig)) == 1
    await rig.advance(10)
    assert len(rig.executor.commands) == 1


async def test_an_answer_that_comes_later_is_not_delayed(rig):
    rig.say()
    await rig.advance(700)
    await rig.answer("click e1\ndone\n")
    assert len(rig.executor.commands) == 1 and waiting(rig) == []


async def test_speech_again_at_400_ms_means_the_click_is_never_sent(rig):
    rig.say("click ok")
    await rig.advance(0)
    await rig.answer("click e1\ndone\n")
    await rig.advance(400)
    rig.say("no cancel that", relation="cancels", goal=2)
    await rig.advance(5_000)
    assert rig.executor.commands == []


async def test_more_speech_on_the_same_text_moves_the_time_on(rig):
    rig.say("click ok", state="STABLE")
    await rig.advance(0)
    await rig.answer("click e1\ndone\n")
    await rig.advance(300)
    rig.say("click ok", state="STABLE", bump=False)  # heard again: last speech is now
    await rig.advance(300)
    assert rig.executor.commands == []
    await rig.advance(260)
    assert len(rig.executor.commands) == 1


@pytest.mark.parametrize("verb", ["scroll down", "hover e1"])
async def test_reversible_commands_are_not_delayed(rig, verb):
    rig.say("do it")
    await rig.advance(0)
    await rig.answer(f"{verb}\ndone\n")
    assert len(rig.executor.commands) == 1


async def test_the_second_command_of_a_goal_is_not_delayed_again(rig):
    rig.say()
    await rig.advance(0)
    await rig.answer("click e1\nclick e1\ndone\n")
    await rig.advance(550)
    assert len(rig.executor.commands) == 2


async def test_the_target_is_located_after_the_wait(rig):
    seen = []
    original = rig.executor.submit

    async def submit(cmd):
        seen.append(rig.clock.t)
        return await original(cmd)

    rig.executor.submit = submit
    rig.say()
    start = rig.clock.t
    await rig.advance(0)
    await rig.answer("click e1\ndone\n")
    await rig.advance(600)
    assert seen and seen[0] - start >= 550 * 1_000_000  # nothing was handed to the executor before


async def test_waiting_is_a_sleep_not_a_loop(rig):
    rig.say()
    await rig.advance(0)
    await rig.answer("click e1\ndone\n")
    await rig.advance(100)
    assert len(rig.clock.sleepers) < 30  # a handful of timers, not one per spin


@pytest.mark.parametrize("rig", [{"regret_ms": 0}], indirect=True)
async def test_zero_switches_the_floor_off(rig):
    rig.say()
    await rig.advance(0)
    await rig.answer("click e1\ndone\n")
    assert len(rig.executor.commands) == 1
