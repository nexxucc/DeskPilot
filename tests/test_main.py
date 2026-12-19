import asyncio

import pytest

from deskpilot import main
from deskpilot.listen.stop import is_stop
from deskpilot.main import TypedSpeech
from deskpilot.state import Slot


def test_only_a_whole_utterance_is_a_stop_word():
    for text in ("Stop.", "Wait", "never mind", "Cancel that request now.", "please stop typing"):
        assert is_stop(text), text
    for text in ("stop the music", "cancel my 3 pm meeting", "scroll down", ""):
        assert not is_stop(text), text


async def test_typed_lines_arrive_complete_and_count_as_new_goals():
    speech, out = TypedSpeech(), Slot()
    task = asyncio.create_task(speech.run(out))
    speech.lines.put_nowait("Scroll down.")
    await out.changed(0)
    first = out.get()
    assert (first.rev, first.goal, first.state, first.relation) == (1, 1, "FINAL", "new")
    speech.lines.put_nowait("   ")
    speech.lines.put_nowait("stop")
    await out.changed(1)
    assert (out.get().rev, out.get().goal, out.get().relation) == (2, 2, "cancels")
    speech.lines.put_nowait(None)
    await asyncio.wait_for(task, 1)


async def test_a_listener_that_gives_up_stops_the_program(monkeypatch):
    agent = asyncio.create_task(asyncio.sleep(60))

    async def fail():
        raise RuntimeError("listening failed twice")

    monkeypatch.setattr(main, "instructions", lambda *a: [asyncio.create_task(fail())])
    with pytest.raises(RuntimeError, match="twice"):
        await main._until_done(agent, Slot(), True, lambda *a, **k: None)
    assert agent.cancelled()
