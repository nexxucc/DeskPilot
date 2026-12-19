import asyncio

from deskpilot.main import TypedSpeech, is_stop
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
