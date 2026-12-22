"""Turn voice activity and transcripts into intents. No clock and no audio: times are passed in.

An utterance opens at speech onset. Each pause brings a transcript of all of it so far (STABLE);
speech that resumes before FINAL belongs to the same utterance. A change to the text bumps `rev`;
a new utterance with words in it, a stop phrase or a correction bumps `goal`. A stop phrase or a
correction may also be what was added after a pause. Speech that goes on too long (a television, people
talking) is closed and dropped, and nothing more is heard until it pauses.

Before the first pause, two partial transcripts in a row that agree are published early, marked
`ready`. That text stays apart from what the pauses say, so stop phrases and corrections are still
matched only after a real pause.
"""

from __future__ import annotations

from difflib import SequenceMatcher

from deskpilot.listen.stop import is_stop
from deskpilot.state import Intent, IntentState, Relation, normalise

MS = 1_000_000
# Said on their own these ask for nothing. "yes" and "no" are not here: they answer a confirmation.
# The spellings of "haan" and "hmm" are from how they are usually written, not fitted to any recording.
BACKCHANNELS = frozenset(
    "hm hmm hmmm mm mhm uh um ah oh okay ok yeah right haan haah han haa ha hah hahn hon hun huh".split()
) | {"mm hmm", "uh huh"}
# Speech that resumes with one of these, and goes on, takes back what was said before the pause.
CORRECTIONS = ("no ", "actually ", "i mean ")


def added_words(before: str, now: str) -> str:
    """What `now` says after what `before` said. The recogniser may respell earlier words when it
    decodes more audio, so the split is where the start of `now` is most like `before`."""
    words, count = now.split(), len(before.split())
    splits = range(max(count - 2, 1), min(count + 2, len(words)) + 1)
    best = max(splits, key=lambda k: _likeness(before, " ".join(words[:k])), default=0)
    if not best or _likeness(before, " ".join(words[:best])) < 0.7:
        return ""  # a different reading of the whole, not something added
    return " ".join(words[best:])


def _likeness(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


class IntentTracker:
    def __init__(
        self,
        pause_ms: int = 200,
        final_ms: int = 600,
        idle_ms: int = 100,
        longest_ms: int = 20_000,
        after: Intent | None = None,
    ) -> None:
        """`after`: the last intent published by an earlier tracker, to keep counting from."""
        self._longest_ns = longest_ms * MS
        self._muted = False  # an overlong utterance was closed and its speech has not paused yet
        self._pause_ns = pause_ms * MS
        self._final_ns = final_ms * MS
        self._idle_ns = idle_ms * MS
        self.utterance = 0  # transcripts are tagged with it, so that late ones are ignored
        self.open = False
        self._speaking = False
        self._hushed = False  # speech began again after a pause, but no new word has been heard yet
        self._now_ns = 0
        self._awaited = 0  # pauses whose transcript has not arrived
        self._said = ""  # text published for this utterance
        self._stopped = False  # that text was a stop phrase
        self._partial = ""  # the latest partial transcript
        self._agreed = ""  # that text and its text, if the partial before it said the same
        self._agreed_text = ""
        self._provisional = False  # what was said comes from partials, the pause's transcript is on its way
        self._early = ""  # text published from partials, before any pause
        self._paused = False  # a pause has been reported in this utterance
        self._ready = False
        self._before = ""  # what had been published when that stop phrase was said
        self._rev = self._goal = 0
        self._text = ""
        self._state: IntentState = "IDLE"
        self._relation: Relation = "new"
        self._onset_ns = self._last_ns = self._final_at_ns = 0
        if after:
            self._rev, self._goal, self._text = after.rev, after.goal, after.text
            self._relation = after.relation

    def _intent(self) -> list[Intent]:
        return [
            Intent(
                self._rev,
                self._goal,
                self._text,
                self._state,
                self._relation,
                self._onset_ns,
                self._last_ns,
                self._ready,
            )
        ]

    def voice(self, speaking: bool, t_ns: int) -> list[Intent]:
        """Call for every audio block with what the pause detector says."""
        self._now_ns = t_ns
        if self._muted:
            self._muted = speaking
            return []
        if speaking:
            if self._hushed:
                return []
            if self.open and self._said and not self._stopped and not self._speaking:
                # A new onset after a pause that was already answered: a breath or the tail of the
                # clip. It counts as speech only once a partial transcript has a word that was not said.
                self._speaking = self._hushed = True
                return []
            if not self.open:
                self.open = True
                self.utterance += 1
                self._onset_ns = t_ns
                self._said, self._stopped, self._awaited = "", False, 0
                self._before = ""
                self._partial, self._early, self._paused, self._ready = "", "", False, False
                self._agreed = self._agreed_text = ""
                self._provisional = False
            self._speaking, self._hushed = True, False
            self._state, self._last_ns = "SPEAKING", t_ns
            return self._intent()
        if self._speaking:  # the detector has just reported a pause
            self._speaking = False
            if not self._hushed:
                self._last_ns = t_ns - self._pause_ns
            self._hushed = False
            self._awaited += 1
            self._paused = True
            return self._at_pause()
        if self.open:
            if self._awaited or t_ns - self._last_ns < self._final_ns:
                return []
            self.open = False
            self._state, self._final_at_ns = "FINAL", t_ns
            return self._intent()
        # Not at once: a slot keeps only the newest value, and FINAL must be seen.
        if self._state == "FINAL" and t_ns - self._final_at_ns >= self._idle_ns:
            self._state = "IDLE"
            return self._intent()
        return []

    def _at_pause(self) -> list[Intent]:
        """The pause is here and its transcript is not. If the last two partials agree, they are
        taken as what was said, and the transcript of the pause only confirms or revises it."""
        words, text = self._agreed, self._agreed_text
        if not words or self._said or self._stopped or words in BACKCHANNELS:
            return []
        if not self._early:
            self._goal, self._relation = self._goal + 1, "new"
        if words != self._early:
            self._rev, self._ready = self._rev + 1, False
        self._said, self._provisional = words, True
        self._text, self._state = text, "STABLE"
        return self._intent()

    def overlong(self, t_ns: int) -> bool:
        return self.open and t_ns - self._onset_ns >= self._longest_ns

    def close(self, t_ns: int, last_part: str) -> list[Intent]:
        """End an overlong utterance. Only a stop phrase said after its last pause still counts."""
        if not self.open:
            return []
        self.open = False
        self._muted, self._speaking, self._hushed = self._speaking, False, False
        self._awaited = 0
        if is_stop(last_part) and not self._stopped:
            self._goal, self._rev = self._goal + 1, self._rev + 1
            self._text, self._relation = last_part, "cancels"
            self._state, self._final_at_ns = "FINAL", t_ns
        else:
            if (self._early and not self._said) or self._provisional:
                self._withdraw()
            self._state = "IDLE"
        return self._intent()

    def heard(self, utterance: int, text: str, complete: bool) -> list[Intent]:
        """A transcript. `complete`: of all audio up to a pause; otherwise made while speaking,
        and then only a stop phrase counts."""
        if not self.open or utterance != self.utterance:
            return []
        if complete:
            self._awaited -= 1
        words = normalise(text)
        state: IntentState = "SPEAKING" if self._speaking and not self._hushed else "STABLE"
        if is_stop(text):
            if self._stopped:
                return []
            self._before = self._said
            self._stopped, self._said, self._ready = True, words, False
            self._provisional = False
            self._goal, self._rev = self._goal + 1, self._rev + 1
            self._text, self._relation, self._state = text, "cancels", state
            return self._intent()
        if not complete:
            return self._partly(text, words)
        if not words or words in BACKCHANNELS:
            if (self._said and not self._provisional) or self._speaking:
                return []
            self.open = False
            if self._early or self._provisional:
                self._withdraw()
            self._state = "IDLE"  # releases commands held while this was being said
            return self._intent()
        # A stop grows into a task only with more words. The same audio spelled another way does not,
        # nor does the whole transcript of "scroll down ... stop".
        if self._stopped and (
            len(words.split()) <= len(self._before.split()) + len(self._said.split())
            or (self._before and is_stop(added_words(self._before, words)))
        ):
            self._state = state
            return self._intent()
        opened_by_partials, self._provisional = self._provisional, False
        if opened_by_partials or (self._early and not self._said):  # the goal was opened by the partials
            if words != (self._said or self._early):
                self._rev, self._ready = self._rev + 1, False
        elif not self._said or self._stopped:  # also a "stop" that grew into a longer sentence
            self._goal, self._rev, self._relation = self._goal + 1, self._rev + 1, "new"
        elif words != self._said:
            self._rev, self._ready = self._rev + 1, False
            added = added_words(self._said, words)
            if added and is_stop(added):  # "scroll down" ... "cancel that"
                self._goal, self._relation = self._goal + 1, "cancels"
                self._said, self._stopped = words, True
                self._text, self._state = text, state
                return self._intent()
            if added.startswith(CORRECTIONS):
                self._goal, self._relation = self._goal + 1, "replaces"
            else:
                self._relation = "extends"
        self._said, self._stopped = words, False
        self._text, self._state = text, state
        return self._intent()

    def _partly(self, text: str, words: str) -> list[Intent]:
        """A partial that is no stop phrase: publish it if the one before said the same."""
        agreed, self._partial = words == self._partial, words
        if self._hushed and words and words != self._said and words not in BACKCHANNELS:
            self._hushed, self._last_ns = False, self._now_ns  # a new word: this is speech after all
            self._state = "SPEAKING"
            return self._intent()
        self._agreed, self._agreed_text = (words, text) if agreed else ("", "")
        if not agreed or self._paused or self._said or not words or words in BACKCHANNELS:
            return []
        if words == self._early:
            return []
        if not self._early:
            self._goal, self._relation = self._goal + 1, "new"
        self._rev += 1
        self._early, self._ready = words, True
        self._text, self._state = text, "SPEAKING"
        return self._intent()

    def _withdraw(self) -> None:
        """The whole transcript does not bear out the early text: a new `rev` cancels its call."""
        self._rev += 1
        self._early, self._said, self._text, self._ready = "", "", "", False
        self._provisional = False
