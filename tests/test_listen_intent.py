import pytest

from deskpilot.listen.intent import MS, IntentTracker
from deskpilot.state import Intent


class Talk:
    """Drive a tracker in 32 ms blocks and keep what it publishes."""

    def __init__(self):
        self.tracker, self.t, self.out = IntentTracker(), 0, []

    def voice(self, speaking, ms):
        for _ in range(0, ms, 32):
            self.t += 32 * MS
            self.out += self.tracker.voice(speaking, self.t)
        return self

    def heard(self, text, complete=True):
        self.out += self.tracker.heard(self.tracker.utterance, text, complete)
        return self

    def say(self, text):
        return self.voice(True, 640).voice(False, 32).heard(text)

    @property
    def last(self):
        return self.out[-1]


def states(intents):
    seen = []
    for intent in intents:
        if not seen or seen[-1] != intent.state:
            seen.append(intent.state)
    return seen


def test_one_utterance_goes_through_every_state():
    talk = Talk().say("Scroll down.").voice(False, 1000)
    assert states(talk.out) == ["SPEAKING", "STABLE", "FINAL", "IDLE"]
    last = talk.last
    assert (last.text, last.rev, last.goal, last.relation) == ("Scroll down.", 1, 1, "new")


def test_onset_keeps_the_previous_text_so_that_nothing_is_cancelled():
    talk = Talk().say("Scroll down.").voice(False, 1000).voice(True, 64)
    assert (talk.last.state, talk.last.text, talk.last.rev, talk.last.goal) == (
        "SPEAKING",
        "Scroll down.",
        1,
        1,
    )


def test_speech_time_is_refreshed_while_talking():
    talk = Talk().voice(True, 320)
    times = [i.t_last_speech_ns for i in talk.out]
    assert all(0 < b - a <= 50 * MS for a, b in zip(times, times[1:], strict=False))


def test_next_utterance_is_a_new_goal():
    talk = Talk().say("Scroll down.").voice(False, 1000).say("Scroll down.")
    assert (talk.last.rev, talk.last.goal, talk.last.relation) == (2, 2, "new")


def test_speech_resumed_before_final_extends_the_same_goal():
    talk = Talk().say("Open the blog").say("Open the blog and click the first post.")
    assert (talk.last.rev, talk.last.goal, talk.last.relation) == (2, 1, "extends")


def test_correction_replaces():
    talk = Talk().say("Scroll down.").say("Scroll down. No, scroll up.")
    assert (talk.last.goal, talk.last.relation) == (2, "replaces")


def test_punctuation_does_not_bump_rev():
    talk = Talk().say("scroll down").say("Scroll down.")
    assert talk.last.rev == 1


def test_stop_cancels_and_is_published_once():
    talk = Talk().voice(True, 320).heard("Stop.", complete=False).heard("stop", complete=False)
    cancels = {(i.rev, i.goal) for i in talk.out if i.relation == "cancels"}
    assert cancels == {(1, 1)}
    talk.voice(False, 32).heard("Stop.").voice(False, 1000)
    assert (talk.last.rev, talk.last.relation, talk.last.state) == (1, "cancels", "IDLE")


def test_stop_that_grows_into_a_sentence_is_a_new_goal():
    talk = Talk().voice(True, 320).heard("Stop", complete=False).voice(True, 320)
    talk.voice(False, 32).heard("Stop the music.")
    assert (talk.last.goal, talk.last.relation, talk.last.text) == (2, "new", "Stop the music.")


def test_other_partials_are_ignored():
    talk = Talk().voice(True, 320).heard("scroll", complete=False)
    assert talk.last.rev == 0 and talk.last.text == ""


def test_backchannel_is_never_published_and_releases_held_commands():
    talk = Talk().say("Scroll down.").voice(False, 1000).say("Okay.")
    assert (talk.last.state, talk.last.text, talk.last.rev, talk.last.goal) == ("IDLE", "Scroll down.", 1, 1)
    assert all(i.text != "Okay." for i in talk.out)


def test_yes_is_published_so_that_it_can_confirm():
    assert Talk().say("Yes.").last.text == "Yes."


def test_no_final_while_a_transcript_is_awaited_and_late_ones_are_dropped():
    talk = Talk().voice(True, 320).voice(False, 2000)
    assert states(talk.out) == ["SPEAKING"]
    talk.heard("Scroll up.").voice(False, 1000)
    assert states(talk.out) == ["SPEAKING", "STABLE", "FINAL", "IDLE"]
    assert talk.tracker.heard(talk.tracker.utterance, "late", True) == []


@pytest.mark.parametrize(
    ("first", "then", "relation", "goal"),
    [
        ("Click the first result.", "Click the first result. Cancel that request now.", "cancels", 2),
        # The first words are read differently once more audio is heard.
        ("Click the first results.", "Click the first result, cancel that request now.", "cancels", 2),
        ("Open my latest blog post.", "Open my latest blog post. Wait, stop.", "cancels", 2),
        ("Scroll down.", "Scroll down. No, scroll up.", "replaces", 2),
        ("Scroll down.", "Scroll down, actually scroll up.", "replaces", 2),
        ("Open my latest blog post.", "Open my latest blog post, please.", "extends", 1),
        ("Turn it up.", "Turn it up. Stop the music.", "extends", 1),
        ("Open the page.", "Open the page. Stop, and then scroll down.", "extends", 1),
    ],
)
def test_what_is_added_after_a_pause(first, then, relation, goal):
    talk = Talk().say(first).say(then)
    assert (talk.last.relation, talk.last.goal, talk.last.rev, talk.last.text) == (relation, goal, 2, then)


def test_endless_talk_is_dropped_and_ignored_until_it_pauses():
    tracker = IntentTracker(longest_ms=1000, after=Intent(3, 2, "scroll down", "IDLE", "new", 0, 0))
    tracker.voice(True, 0)
    assert not tracker.overlong(999 * MS)
    assert tracker.overlong(1000 * MS)
    (dropped,) = tracker.close(1000 * MS, "and in other news")
    assert (dropped.state, dropped.text, dropped.rev, dropped.goal) == ("IDLE", "scroll down", 3, 2)
    assert tracker.voice(True, 1100 * MS) == []
    assert tracker.voice(False, 1300 * MS) == []
    assert tracker.voice(True, 1500 * MS)[0].state == "SPEAKING"


def test_a_stop_after_the_last_pause_of_endless_talk_still_cancels():
    tracker = IntentTracker(longest_ms=1000)
    tracker.voice(True, 0)
    (intent,) = tracker.close(1000 * MS, "Stop.")
    assert (intent.relation, intent.goal, intent.state) == ("cancels", 1, "FINAL")


@pytest.mark.parametrize("text", ["Haan.", "Han.", "Huh?", "Hmmm."])
def test_spellings_of_a_backchannel_ask_for_nothing(text):
    tracker = IntentTracker()
    tracker.voice(True, 0)
    tracker.voice(False, 200 * MS)
    assert [i.state for i in tracker.heard(1, text, complete=True)] == ["IDLE"]


def _partials(talk, *texts):
    for text in texts:
        talk.voice(True, 256).heard(text, complete=False)
    return talk


def test_partials_that_agree_become_stable_at_the_pause_without_waiting_for_the_transcript():
    talk = _partials(Talk(), "scroll", "Scroll down.", "Scroll down.")
    before = len(talk.out)
    talk.voice(False, 32)
    published = talk.out[before:]
    assert [i.state for i in published] == ["STABLE"]
    assert published[0].text == "Scroll down."
    rev = published[0].rev
    talk.heard("Scroll down.")  # the transcript of the pause says the same
    assert talk.last.rev == rev and talk.last.state == "STABLE"
    assert talk.last.relation == "new"


def test_the_transcript_of_the_pause_revises_what_the_partials_said():
    talk = _partials(Talk(), "scroll", "scroll down", "scroll down").voice(False, 32)
    rev, goal = talk.last.rev, talk.last.goal
    talk.heard("Scroll down slowly.")
    assert talk.last.text == "Scroll down slowly."
    assert talk.last.rev == rev + 1 and talk.last.goal == goal
    assert talk.last.relation == "new"  # nothing was said after a pause: the same goal, read better


def test_partials_that_differ_wait_for_the_transcript():
    talk = _partials(Talk(), "scroll", "scroll down").voice(False, 32)
    assert all(i.state == "SPEAKING" for i in talk.out)
    talk.heard("Scroll down.")
    assert talk.last.state == "STABLE" and talk.last.text == "Scroll down."


def test_nothing_is_stable_at_the_pause_for_a_stop_phrase_or_a_backchannel():
    talk = _partials(Talk(), "stop", "stop").voice(False, 32)
    assert [i.relation for i in talk.out if i.state == "STABLE"] == []
    talk = _partials(Talk(), "hmm", "hmm").voice(False, 32)
    assert all(i.state == "SPEAKING" for i in talk.out)


def test_text_taken_from_partials_is_withdrawn_when_the_transcript_is_empty():
    talk = _partials(Talk(), "scroll down", "scroll down").voice(False, 32)
    assert talk.last.state == "STABLE"
    talk.heard("")
    assert talk.last.text == "" and talk.last.state == "IDLE"
    assert talk.last.rev > 0


def test_words_that_only_the_transcript_of_the_pause_has_are_not_matched_as_a_stop():
    talk = _partials(Talk(), "scroll down", "scroll down").voice(False, 32)
    goal, rev = talk.last.goal, talk.last.rev
    talk.heard("Scroll down. Cancel that.")  # no pause came before them
    assert talk.last.relation == "new" and talk.last.goal == goal
    assert talk.last.rev == rev + 1 and talk.last.text == "Scroll down. Cancel that."


def test_a_second_onset_without_new_words_keeps_stable():
    talk = Talk().say("Type hello")
    before = len(talk.out)
    talk.voice(True, 320).heard("Type hello.", complete=False).voice(False, 64)
    assert states(talk.out[before:]) == []  # nothing is published: no SPEAKING
    talk.heard("Type hello.")
    assert talk.last.state == "STABLE" and talk.last.rev == 1
    talk.voice(False, 1000)
    assert states(talk.out[before:]) == ["STABLE", "FINAL", "IDLE"]


def test_the_noise_onset_is_not_the_last_speech():
    talk = Talk().say("Type hello")
    stable_last = talk.last.t_last_speech_ns
    talk.voice(True, 320).voice(False, 64).heard("Type hello")
    assert talk.last.t_last_speech_ns == stable_last


def test_a_second_onset_with_a_new_word_is_speech_again():
    talk = Talk().say("Type hello")
    talk.voice(True, 320).heard("Type hello world", complete=False)
    assert talk.last.state == "SPEAKING" and talk.last.rev == 1
    talk.voice(False, 64).heard("Type hello world")
    assert (talk.last.state, talk.last.rev, talk.last.relation) == ("STABLE", 2, "extends")


def test_a_stop_said_after_a_noise_onset_still_cancels():
    talk = Talk().say("Scroll down")
    talk.voice(True, 320).voice(False, 64).heard("Scroll down stop")
    assert talk.last.relation == "cancels"
