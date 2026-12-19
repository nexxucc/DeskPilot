"""The listening process seen from outside: what happens when it dies."""

import asyncio

import pytest

from deskpilot.listen.speech import MicSpeech
from deskpilot.state import Intent, Slot


def dies_after_one_intent(source, out, after):
    rev = after.rev + 1 if after else 1
    out.send((0, Intent(rev, rev, "scroll down", "FINAL", "new", 0, 0)))
    raise SystemExit(3)


def test_restarts_once_keeps_counting_and_then_gives_up():
    events = []
    speech = MicSpeech(emit=lambda ev, t_ns, **k: events.append(ev), listen=dies_after_one_intent)
    slot = Slot()
    with pytest.raises(RuntimeError, match="failed twice .*exit code 3"):
        asyncio.run(asyncio.wait_for(speech.run(slot), 30))
    assert events.count("stt_restart") == 1
    assert slot.get().rev == 2
