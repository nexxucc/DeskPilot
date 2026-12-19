"""Stop words heard while speech goes on, with a scripted detector and recogniser."""

from concurrent.futures import Future

import numpy as np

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


def test_other_words_heard_while_speaking_publish_no_text():
    out = Script().run(1.0, True, "Scroll down.")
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
