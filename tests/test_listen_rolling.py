"""Stop words heard while speech goes on, with a scripted detector and recogniser."""

from concurrent.futures import Future

import numpy as np
import pytest

from deskpilot.listen.audio import BLOCK, RATE
from deskpilot.listen.speech import Listener


class Now:
    """A pool that decodes at once."""

    def submit(self, fn, *args):
        future = Future()
        future.set_result(fn(*args))
        return future


class Script:
    def __init__(self) -> None:
        self.speaking, self.text, self.t, self.decoded = False, "", 0, []
        self.listener = Listener(lambda block: self.speaking, self.decode, Now())

    def decode(self, audio: np.ndarray) -> str:
        self.decoded.append(len(audio))
        return self.text

    def run(self, seconds: float, speaking: bool, text: str = "") -> list:
        self.speaking, self.text, out = speaking, text, []
        for _ in range(int(seconds * RATE / BLOCK)):
            self.t += BLOCK * 10**9 // RATE
            out += self.listener.feed(np.zeros(BLOCK, np.float32), self.t)
        return out


def test_stop_word_cancels_before_the_pause():
    out = Script().run(0.6, True, "Stop.")
    assert [i.relation for i in out if i.relation == "cancels"]
    assert out[-1].state == "SPEAKING"


def test_one_partial_publishes_no_text():
    out = Script().run(0.4, True, "Scroll down.")
    assert {i.text for i in out} == {""}


def test_no_decoding_long_after_speech_started():
    script = Script()
    script.run(3.0, True, "open")
    count = len(script.decoded)
    script.run(3.0, True, "open")
    assert len(script.decoded) == count


def test_stop_said_after_a_pause_does_not_become_a_new_goal():
    script = Script()
    script.run(0.6, True, "scroll down")
    script.run(0.3, False, "scroll down")
    stopped = script.run(0.6, True, "stop")
    cancel = next(i for i in stopped if i.relation == "cancels")
    after = script.run(1.5, False, "scroll down stop")
    assert {(i.goal, i.relation) for i in after} == {(cancel.goal, "cancels")}


def test_stop_that_grows_into_a_sentence_is_a_new_goal():
    script = Script()
    first = script.run(0.6, True, "stop")
    after = script.run(1.5, False, "stop the music")
    assert after[-1].relation == "new"
    assert after[-1].goal > first[-1].goal


def test_stop_worded_differently_by_the_full_decode_stays_a_stop():
    script = Script()
    script.run(0.6, True, "wait")
    after = script.run(1.5, False, "weight")
    assert {i.relation for i in after} == {"cancels"}


def test_ready_only_after_two_agreeing_partials():
    script = Script()
    first = script.run(0.4, True, "scroll down")  # one partial so far
    assert not any(i.ready for i in first)
    second = script.run(0.3, True, "Scroll down.")
    assert second[-1].ready and second[-1].state == "SPEAKING"
    assert second[-1].text == "Scroll down."


def test_pause_that_agrees_keeps_the_rev_and_stays_ready():
    script = Script()
    early = script.run(1.0, True, "scroll down")[-1]
    stable = script.run(0.2, False, "Scroll down.")[-1]
    assert (stable.rev, stable.goal, stable.state) == (early.rev, early.goal, "STABLE")
    assert stable.ready


def test_ready_is_reset_when_the_text_changes():
    script = Script()
    early = script.run(1.0, True, "scroll")[-1]
    stable = script.run(0.2, False, "scroll down")[-1]
    assert early.ready and not stable.ready
    assert stable.rev > early.rev
    assert (stable.goal, stable.relation) == (early.goal, "new")


def test_never_ready_for_a_backchannel_or_a_stop_phrase():
    for text in ("Hmm.", "Okay.", "Stop.", "Never mind."):
        script = Script()
        out = script.run(1.5, True, text) + script.run(1.0, False, text)
        assert not any(i.ready for i in out), text


def test_early_text_the_whole_decode_rejects_is_withdrawn():
    script = Script()
    early = script.run(1.0, True, "open")[-1]
    after = script.run(0.2, False, "hmm")[-1]
    assert after.rev > early.rev
    assert (after.text, after.ready, after.state) == ("", False, "IDLE")


def test_stop_without_a_pause_is_not_matched_against_early_text():
    script = Script()
    script.run(1.0, True, "scroll down")
    after = script.run(1.0, False, "scroll down wait")
    assert "cancels" not in {i.relation for i in after}


def test_not_ready_from_partials_after_a_pause():
    script = Script()
    script.run(0.6, True, "open my")
    script.run(0.3, False, "open my")
    out = script.run(1.0, True, "blog")
    assert {i.text for i in out} == {"open my"}


def test_new_utterance_starts_not_ready():
    script = Script()
    script.run(1.0, True, "scroll down")
    script.run(1.5, False, "scroll down")
    assert not script.run(0.1, True, "")[-1].ready


@pytest.mark.parametrize("heard", ["", "Hmm."])
def test_withdrawn_early_text_does_not_bring_back_the_earlier_goal(heard):
    script = Script()
    script.run(0.3, True, "scroll down")
    running = script.run(1.5, False, "scroll down")[-1]
    early = script.run(1.0, True, "open")[-1]
    after = script.run(1.5, False, heard)
    later = after + script.run(0.1, True, "")
    assert early.ready and early.goal > running.goal
    assert after[-1].rev > early.rev and not after[-1].ready and after[-1].text == ""
    assert {(i.goal, i.text) for i in later[1:]} == {(early.goal, "")}
