"""Decides when to call the model, and passes its commands to the executor in order.

One call at a time. A changed intent cancels it; a changed frame never does, because the screen is checked
again when each command is dispatched. An active goal always has something pending: a call, a command,
or a trigger for the next call. Otherwise it is ended with `goal_failed`.

The picture is encoded ahead of the call that will carry it, while the user is still talking.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import httpx

from deskpilot.infer.client import ModelError
from deskpilot.infer.ledger import BudgetExceeded
from deskpilot.infer.parser import CONTROL, LineParser, Parsed, Unparsed
from deskpilot.infer.prompt import build_request, wants_image
from deskpilot.state import (
    Command,
    Element,
    ElementProvider,
    Executor,
    Intent,
    ModelClient,
    Slot,
    Snapshot,
    normalise,
    now_ns,
)

MS = 1_000_000
RECALL_REASONS = frozenset({"gone", "covered", "disabled", "patch_mismatch"})
NORMAL_VERBS = frozenset({"click", "dblclick", "rclick", "type", "key", "open", "goto", "click_xy"})
BLOCKED_REASONS = frozenset({"covered", "disabled"})  # the target is there but cannot be used yet
YES = frozenset({"yes", "yep", "yes please", "confirm", "go ahead", "do it", "send it"})
NO = frozenset({"no", "dont", "no dont"})
# A scroll that is the whole instruction, or the whole of a correction at its end.
ONE_SCROLL = re.compile(
    r"(?:(?:.* )?(?:no|actually|i mean) |(?:please |can you |could you )?)"
    r"(?:scroll|page) (?:up|down|left|right)(?: a (?:bit|little))?(?: please)?"
)


@dataclass(frozen=True)
class Config:
    silence_ms: int = 150  # a partial is enough after this much silence
    early_start: bool = True  # one call per utterance on a `ready` partial, held until STABLE
    max_calls_before_final: int = 2
    max_retry_after_ms: int = 3_000  # a longer wait is not worth retrying
    max_limit_wait_ms: int = 25_000  # for the per-minute limit, which is worth waiting out
    text_when_limited: bool = True  # send elements only when a picture does not fit; off when measuring
    min_call_gap_ms: int = 250
    settle_timeout_ms: int = 400
    wait_timeout_ms: int = 2_000
    max_calls_per_goal: int = 15
    max_goal_s: int = 60
    image: str = "when_needed"  # or "always": the first call of a goal carries a picture, as in version 1
    max_reasks: int = 2  # asks in a row after drops with nothing run; then the screen has to change
    watch_max_ms: int = 10_000  # how long a covered or disabled target is watched before asking again
    watch_poll_ms: int = 100
    max_watches_per_goal: int = 2
    regret_ms: int = 550  # a normal command runs no earlier than this after the last speech
    suspend_max_ms: int = 5_000  # a task put aside for a new sentence goes on after this, whatever happens
    confirm_window_ms: int = 10_000  # to start saying yes
    deadline_ms: int = 5_000  # after the call started
    max_tokens: int = 200
    sendable_wait_ms: int = 2_000  # for a snapshot that may be sent, before the first call of a goal
    sendable_wait_running_ms: int = 10_000  # the same once the goal has made a call: a dialog may pass
    preencode_gap_ms: int = 250  # between two encodes made ahead of a call
    warmup: bool = False
    warmup_gap_ms: int = 2_000


class Clock:
    now_ns = staticmethod(now_ns)

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


@dataclass
class _Goal:
    number: int = -1
    active: bool = False
    calls: int = 0
    t_first_call_ns: int | None = None
    history: list[str] = field(default_factory=list)
    force_image: bool = False
    final: bool = False  # the utterance is complete
    retried: bool = False  # one retry, until a command runs again
    retry_at_ns: int = 0
    text_only: bool = False  # the next call goes without its picture: it did not fit the limit
    scrolled: tuple | None = None  # (gen, direction, element) if the last thing done was a scroll
    instruction: str | None = None  # kept when the goal goes on after a spoken "yes" or a suspension
    looked: bool = False  # the model has asked for the picture once: no second time
    text: str = ""  # what was said for this goal, as of its latest revision
    watches: int = 0  # covered or disabled targets watched so far
    recalled: set = field(default_factory=set)  # targets whose first blocked drop already asked again
    blocked: Element | None = None  # a covered or disabled target the last drop was about, nothing done since
    resumed: bool = False  # taken up again after a suspension
    reasks: int = 0  # immediate re-asks after a drop, since a command last ran


@dataclass
class _Suspended:
    """A running task put aside while the model is asked about a new sentence."""

    goal: _Goal
    text: str
    t_ns: int | None = None  # since when the new sentence has been quiet and unanswered; None while busy


@dataclass
class _Pending:
    """An irreversible command waiting for the user's yes."""

    command: Command
    description: str
    turn: _Turn
    goal: _Goal
    expires_ns: int


@dataclass
class _Turn:
    """One model call and the commands it produced."""

    gen: int
    snapshot: Snapshot
    rev: int
    goal: int
    t_start_ns: int
    with_image: bool
    text: str  # the instruction the model was given
    fallback: str | None = None  # why this call is not the one that was meant
    early: bool = False  # asked about a `ready` partial that is not STABLE yet: nothing runs
    pre_final: bool = False  # started before the utterance was complete
    queue: deque = field(default_factory=deque)
    streaming: bool = True
    closed: bool = False  # nothing more from this call may run
    executed: int = 0
    t_executed_ns: int = 0
    error: Exception | None = None
    unparsed: bool = False


class Scheduler:
    def __init__(
        self,
        intents: Slot[Intent],
        snapshots: Slot[Snapshot],
        model: ModelClient,
        executor: Executor,
        emit: Callable[..., None] = lambda ev, t_ns=None, **extra: None,
        config: Config | None = None,
        clock: Clock | None = None,
        scene: str = "",
        on_call: Callable[[Snapshot], None] = lambda snapshot: None,
        elements: ElementProvider | None = None,
    ) -> None:
        self.intents = intents
        self.snapshots = snapshots
        self.model = model
        self.executor = executor
        self.emit = emit
        self.config = config or Config()
        self.clock = clock or Clock()
        self.scene = scene
        self.on_call = on_call  # told which snapshot each call is about
        self.elements = elements  # to watch a covered target; without it the model is asked again at once
        self._pending: _Pending | None = None
        self._suspended: _Suspended | None = None

        self.gen = 0
        self.goal = _Goal()
        self._early_onset_ns: int | None = None  # the utterance that has had its early call
        self.wasted_calls = 0  # discarded unused because the text went on
        self._rev = -1
        self._trigger: str | None = None
        self._t_trigger_ns = 0  # when the event behind triggers b and d happened
        self._seq_trigger = 0
        self._t_private_ns: int | None = None  # since when a call has waited for a sendable snapshot
        self._last_call_ns: int | None = None
        self._turn: _Turn | None = None
        self._stream_task: asyncio.Task | None = None
        self._command_id = 0
        self._t_onset_seen = -1
        self._t_warm_ns: int | None = None
        self._warm_task: asyncio.Task | None = None
        self._watch_task: asyncio.Task | None = None
        self._watched_ns = 0  # when the watched target could be reached again; 0 = not yet
        self._t_watch_ns = 0
        self._encode_task: asyncio.Task | None = None
        self._t_encode_ns: int | None = None
        self._encoded_ahead = False  # something is ready for the current utterance or goal
        self._wake = asyncio.Event()  # the call loop has something to look at
        self._work = asyncio.Event()  # the dispatcher has something to look at

    async def run(self) -> None:
        tasks = [
            asyncio.create_task(self._watch(self.intents)),
            asyncio.create_task(self._watch(self.snapshots)),
            asyncio.create_task(self._dispatch()),
        ]
        try:
            while True:
                self._wake.clear()
                self._sync_intent()
                delays = [d for d in (self._suspension(), self._step(), self._preencode()) if d is not None]
                await self._sleep(min(delays, default=None))
                for task in [*tasks, self._stream_task, self._encode_task]:
                    if task and task.done() and not task.cancelled():
                        task.result()  # a crash in a task must not pass silently
        finally:
            tasks += [
                t for t in (self._stream_task, self._warm_task, self._encode_task, self._watch_task) if t
            ]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    # --- inputs ---

    async def _watch(self, slot: Slot) -> None:
        version = 0
        while True:
            version = await slot.changed(version)
            self._wake.set()
            self._work.set()

    def _sync_intent(self) -> None:
        intent = self.intents.get()
        if intent is None:
            return
        if self.config.warmup:
            self._maybe_warm(intent)
        if intent.rev != self._rev:
            self._new_rev(intent)
        if intent.state in ("FINAL", "IDLE"):
            self.goal.final = True
        if intent.state != "SPEAKING" and self._turn and self._turn.rev == intent.rev:
            self._turn.early = False  # the text it was asked about is the whole of it
        if self._pending:
            self._check_confirmation(intent)

    def _check_confirmation(self, intent: Intent) -> None:
        """Only the next utterance, as a whole, can confirm; anything else discards the command."""
        pending = self._pending
        if intent.rev == pending.command.rev:
            return  # still the utterance that asked for it
        text = normalise(intent.text)
        if intent.relation == "cancels" or intent.t_onset_ns > pending.expires_ns:
            self._pending = None
            return
        if intent.state == "SPEAKING" or not text:  # a guess from partials, or one taken back
            return
        if not any(a == text or a.startswith(f"{text} ") for a in YES | NO):
            self._pending = None
        elif intent.state in ("FINAL", "IDLE"):
            self._pending = None
            if text in YES:
                self._resume(pending, intent)
            elif text in NO:  # an answer, not an instruction: nothing to ask the model
                self.goal.active = False
                self._trigger = None

    def _resume(self, pending: _Pending, intent: Intent) -> None:
        """Run the confirmed command, then go on with the goal it belonged to."""
        self.goal = _Goal(
            number=intent.goal,
            active=True,
            calls=pending.goal.calls,
            history=pending.goal.history,
            final=True,
            instruction=pending.turn.text,
        )
        self._trigger = None
        self.gen += 1
        now = self.clock.now_ns()
        command = replace(
            pending.command,
            gen=self.gen,
            rev=intent.rev,
            goal=intent.goal,
            t_emitted_ns=now,
            deadline_ns=now + self.config.deadline_ms * MS,
            confirmed=True,
        )
        turn = replace(pending.turn, gen=self.gen, rev=intent.rev, goal=intent.goal, t_start_ns=now)
        turn.early = turn.pre_final = False
        turn.queue = deque([(command, pending.description)])
        turn.streaming = turn.closed = turn.unparsed = False
        turn.executed, turn.error = 0, None
        self._turn = turn
        self._work.set()

    def _new_rev(self, intent: Intent) -> None:
        self._rev = intent.rev
        self._count_wasted()
        wanted = intent.relation != "cancels" and intent.state != "IDLE" and bool(intent.text.strip())
        if intent.goal != self.goal.number or self.goal.resumed:
            if intent.relation == "cancels":
                self._suspended = None  # a stop ends the task that was put aside too
            elif intent.relation == "new" and wanted:
                self._suspend()
            self.goal = _Goal(number=intent.goal)
        if wanted:
            self.goal.text = intent.text
        self._cancel()
        self._t_private_ns = None
        self.goal.active = wanted
        self.goal.retried = False
        self.goal.instruction = None
        self._trigger = "a" if wanted else None

    def _suspend(self) -> None:
        """A new sentence while a task runs: put the task aside until the model says what the sentence is."""
        goal = self.goal
        if self._suspended or not goal.active or self._pending:
            return  # a second sentence in a row replaces the first question; the task stays aside
        self._suspended = _Suspended(goal, goal.instruction or goal.text)
        self.emit("guard", goal=goal.number, gen=self.gen, outcome="suspended", reason="new_sentence")

    def _asking(self) -> bool:
        """The new sentence is still being said, or a call about it is waiting or in flight."""
        intent, turn = self.intents.get(), self._turn
        if intent is not None and intent.state == "SPEAKING":
            return True
        if self.goal.active and self._trigger is not None:
            return True
        return turn is not None and not turn.closed and (turn.streaming or bool(turn.queue))

    def _suspension(self) -> float | None:
        """Seconds until a suspended task goes on by itself: counted only while nothing is being asked."""
        held = self._suspended
        if held is None:
            return None
        now = self.clock.now_ns()
        if self._asking():
            held.t_ns = None
            return None
        if held.t_ns is None:
            held.t_ns = now
        left = held.t_ns + self.config.suspend_max_ms * MS - now
        if left > 0:
            return left / 1e9
        self._resume_suspended("timeout")
        return None

    def _resume_suspended(self, reason: str) -> None:
        """Go on with the task that was put aside, from its history, with a new call."""
        held, self._suspended = self._suspended, None
        intent = self.intents.get()
        if held is None or intent is None:
            return
        if self._turn and not self._turn.closed:
            self._cancel()  # the call about the new sentence is not wanted any more
        goal = held.goal
        goal.number, goal.active, goal.final, goal.resumed = intent.goal, True, True, True
        goal.retried, goal.instruction = False, held.text
        self.goal = goal
        self._trigger = "c"
        self.emit("guard", goal=goal.number, gen=self.gen, outcome="resumed", reason=reason)
        self._wake.set()

    def _owner(self, turn: _Turn) -> _Goal | None:
        """The goal a call belongs to, also while that goal is put aside."""
        if turn.goal == self.goal.number:
            return self.goal
        if self._suspended and turn.goal == self._suspended.goal.number:
            return self._suspended.goal
        return None

    def _count_wasted(self) -> None:
        turn = self._turn
        if not turn or not turn.pre_final or turn.executed or turn.error or self._pending:
            return
        turn.pre_final = False  # once per call
        self.wasted_calls += 1
        self.emit("guard", gen=turn.gen, rev=turn.rev, outcome="wasted", reason="text_changed")

    def _cancel(self) -> None:
        """The intent changed: nothing from earlier calls may run."""
        self.gen += 1
        self._stop_watch()
        self._stop_turn()
        self.executor.cancel_before(self.gen)

    def _stop_watch(self) -> None:
        if self._watch_task and not self._watch_task.done():
            self._watch_task.cancel()
        self._watch_task = None

    def _stop_turn(self) -> None:
        if self._turn:
            self._turn.closed = True
            self._turn.queue.clear()
        if self._stream_task and not self._stream_task.done():
            self._stream_task.cancel()
        self._work.set()

    # --- when to call ---

    def _step(self) -> float | None:
        """Start a call if one is due. Returns the seconds until it is, or None to wait for an event."""
        snapshot = self.snapshots.get()
        if not self.goal.active or self._trigger is None or snapshot is None or self._pending:
            return None
        now = self.clock.now_ns()
        cfg = self.config
        intent = self.intents.get()
        if intent.state == "SPEAKING" and intent.t_onset_ns == self._early_onset_ns:
            return None  # the other call before FINAL is kept for STABLE
        if not self.goal.final and self.goal.calls >= cfg.max_calls_before_final:
            return None  # the rest of the sentence is worth more than another guess
        due = self._due_ns(snapshot, now)
        if self._last_call_ns is not None:
            due = max(due, self._last_call_ns + cfg.min_call_gap_ms * MS)
        if due > now:
            return (due - now) / 1e9
        if not snapshot.sendable:
            if self._t_private_ns is None:
                self._t_private_ns = now
            wait = cfg.sendable_wait_running_ms if self.goal.calls else cfg.sendable_wait_ms
            left = self._t_private_ns + wait * MS - now
            if left > 0:
                return left / 1e9
            self._fail("screen is private")
            return None
        self._t_private_ns = None
        first = self.goal.t_first_call_ns
        out_of_time = first is not None and now - first >= cfg.max_goal_s * 1000 * MS
        if self.goal.calls >= cfg.max_calls_per_goal or out_of_time:
            self._fail("goal_limit")
            return None
        self._start_call(snapshot, now)
        return None

    def _due_ns(self, snapshot: Snapshot, now: int) -> int:
        cfg = self.config
        if self._trigger == "a":
            intent = self.intents.get()
            # `ready` never takes the last call before FINAL
            early = cfg.early_start and intent.ready and self.goal.calls < cfg.max_calls_before_final - 1
            if intent.state in ("STABLE", "FINAL") or early:
                return now
            return intent.t_last_speech_ns + cfg.silence_ms * MS
        if self._trigger == "b":
            if snapshot.settled and snapshot.t_capture_ns > self._t_trigger_ns:
                return now
            return self._t_trigger_ns + cfg.settle_timeout_ms * MS
        if self._trigger == "d":
            if snapshot.settled and snapshot.seq > self._seq_trigger:
                return now
            return self._t_trigger_ns + cfg.wait_timeout_ms * MS
        if self._trigger == "r":
            if snapshot.settled and snapshot.seq > self._seq_trigger:
                return now
            return self._t_trigger_ns + cfg.watch_max_ms * MS
        if self._trigger == "e":
            return self.goal.retry_at_ns
        if self._trigger == "w":
            give_up = self._t_watch_ns + cfg.watch_max_ms * MS
            if self._watched_ns:
                if snapshot.settled and snapshot.t_capture_ns > self._watched_ns:
                    return now
                return min(give_up, self._watched_ns + cfg.settle_timeout_ms * MS)
            return give_up  # the watch wakes the loop as soon as the target can be reached
        return now  # c

    def _start_call(self, snapshot: Snapshot, now: int) -> None:
        intent = self.intents.get()
        trigger, self._trigger = self._trigger, None
        self._stop_watch()
        index = self.goal.calls
        self.goal.calls += 1
        if self.goal.t_first_call_ns is None:
            self.goal.t_first_call_ns = now
        self._last_call_ns = now
        text = self.goal.instruction or intent.text
        with_image = wants_image(
            call_index=index,
            elements=snapshot.elements,
            force=self.goal.force_image,
            instruction=text,
            policy=self.config.image,
        )
        fallback = "rate_limit" if self.goal.text_only else None
        if fallback:
            with_image = False
        self.goal.force_image = self.goal.text_only = False
        self.gen += 1
        turn = _Turn(self.gen, snapshot, intent.rev, intent.goal, now, with_image, text, fallback=fallback)
        turn.pre_final = not self.goal.final
        turn.early = self.config.early_start and intent.ready and intent.state == "SPEAKING"
        if turn.early:
            self._early_onset_ns = intent.t_onset_ns
        # "early": without `ready` this call would not have been made yet
        quiet_ns = intent.t_last_speech_ns + self.config.silence_ms * MS
        if trigger == "a" and turn.early and now < quiet_ns:
            trigger = "early"
        self.on_call(snapshot)
        self._turn = turn
        history = list(self.goal.history)
        previous = self._stream_task
        self._stream_task = asyncio.create_task(self._call(turn, history, index, trigger, previous))

    # --- encoding ahead ---

    def _preencode(self) -> float | None:
        """Have the picture ready before the call needs it. Returns the seconds until an encode may start."""
        intent, snapshot = self.intents.get(), self.snapshots.get()
        speaking = intent is not None and intent.state == "SPEAKING"
        if snapshot is None or not (speaking or self._next_call_needs_image(snapshot)):
            self._encoded_ahead = False
            return None
        # the newest one at first; after that only a screen that has come to rest is worth it
        worth = snapshot.settled or not self._encoded_ahead
        if not (snapshot.sendable and worth):
            return None
        if snapshot.frame.encoded:
            self._encoded_ahead = True
            return None
        if self._encode_task and not self._encode_task.done():
            return None  # looked at again when it is done
        now = self.clock.now_ns()
        if self._t_encode_ns is not None:
            due = self._t_encode_ns + self.config.preencode_gap_ms * MS
            if due > now:
                return (due - now) / 1e9
        self._t_encode_ns = now
        self._encoded_ahead = True
        self._encode_task = asyncio.create_task(self._guarded("encode", self._encode(snapshot)))
        return None

    def _next_call_needs_image(self, snapshot: Snapshot) -> bool:
        intent = self.intents.get()
        return self.goal.active and wants_image(
            call_index=self.goal.calls,
            elements=snapshot.elements,
            force=self.goal.force_image,
            instruction=self.goal.instruction or (intent.text if intent else ""),
            policy=self.config.image,
        )

    async def _encode(self, snapshot: Snapshot) -> None:
        try:
            await asyncio.to_thread(snapshot.frame.jpeg)
        finally:
            self._wake.set()

    async def _call(self, turn, history, index, trigger, previous) -> None:
        if previous:  # single flight: the cancelled call has to be gone first
            await asyncio.wait([previous])
        ids = {"seq": turn.snapshot.seq, "rev": turn.rev, "goal": turn.goal, "gen": turn.gen}
        finish = "cancelled"
        started = False
        parser = LineParser()
        try:
            image, waited_ms = None, None
            if turn.with_image:
                t_encode = self.clock.now_ns()
                image = await asyncio.to_thread(turn.snapshot.frame.jpeg)
                waited_ms = round((self.clock.now_ns() - t_encode) / MS, 1)
            request = build_request(
                turn.snapshot,
                turn.text,
                history,
                image,
                scene=self.scene,
                step=index,
                max_tokens=self.config.max_tokens,
            )
            self.emit(
                "call_start",
                **ids,
                trigger=trigger,
                image_bytes=len(image or b""),
                mode="image" if image else "text",
                encode_wait_ms=waited_ms,
                fallback=turn.fallback,
                listed=[el.id for el in turn.snapshot.elements[:40]],
                listed_count=len(turn.snapshot.elements),
            )
            started = True
            async with contextlib.aclosing(self.model.stream(request)) as stream:
                async for chunk in stream:
                    if finish == "cancelled":
                        self.emit("first_token", **ids)
                        finish = "streaming"
                    for item in parser.feed(chunk):
                        self._accept(turn, item, ids)
                    if turn.closed:
                        break
            finish = "cancelled" if turn.closed else "ok"
        except (BudgetExceeded, ModelError, httpx.HTTPError) as error:
            turn.error = error
            finish = f"error: {error}"[:200]
        except asyncio.CancelledError:
            finish = "cancelled"
            raise
        finally:
            turn.streaming = False
            if started:
                stats = getattr(self.model, "last_stats", None)
                self.emit("call_end", **ids, finish=finish, usage=stats.usage if stats else None)
            self._work.set()
            self._wake.set()

    def _accept(self, turn: _Turn, item: Parsed | Unparsed, ids: dict) -> None:
        if turn.closed:
            return
        if isinstance(item, Unparsed):
            turn.unparsed = True
            self.emit("guard", **ids, outcome="dropped", reason="unparseable", line=item.line[:100])
            return
        if item.verb == "click_xy" and turn.fallback:  # a point on a picture the model never saw
            turn.unparsed = True
            self.emit("guard", **ids, outcome="dropped", reason="no_picture", line=item.line[:100])
            return
        if item.verb != "none" and turn.goal == self.goal.number:
            self._suspended = None  # the new sentence is an instruction: the old task is over
        args = item.args
        if item.verb == "click_xy":  # screenshot pixels to physical pixels
            args = turn.snapshot.frame.to_screen(*args)
        self._command_id += 1
        command = Command(
            id=self._command_id,
            gen=turn.gen,
            seq=turn.snapshot.seq,
            rev=turn.rev,
            goal=turn.goal,
            verb=item.verb,
            args=args,
            target=item.target,
            t_emitted_ns=self.clock.now_ns(),
            deadline_ns=turn.t_start_ns + self.config.deadline_ms * MS,
        )
        self.emit("cmd_emitted", **ids, cmd=command.id, verb=command.verb)
        turn.queue.append((command, self._describe(turn.snapshot, item)))
        self._work.set()

    @staticmethod
    def _describe(snapshot: Snapshot, item: Parsed) -> str:
        """The line as it goes into the history, with the element's name if it has one."""
        for el in snapshot.elements:
            if el.id == item.target:
                return f'{item.line}  ({el.role} "{" ".join(el.name.split())[:40]}")'
        return item.line

    # --- dispatch ---

    async def _dispatch(self) -> None:
        finished: _Turn | None = None
        while True:
            self._work.clear()
            turn = self._turn
            if turn and turn is not finished:
                while turn.queue and not turn.closed:
                    await self._run_next(turn)
                if not turn.streaming and not turn.queue:
                    finished = turn
                    self._finish(turn)
                    continue
            if self._turn is turn:
                await self._work.wait()

    async def _run_next(self, turn: _Turn) -> None:
        command, description = turn.queue[0]
        version = self.intents.version
        if turn.early:  # the sentence may go on: not even a scroll, and no "done", until it is STABLE
            self._sync_intent()
            if turn.early:
                await self._intent_after(version, turn)
                return
        if command.verb in CONTROL:
            turn.queue.popleft()
            self._control(turn, command.verb)
            return
        await self._regret(turn, command)
        self._sync_intent()  # a new rev must cancel before anything is sent
        if turn.closed:
            return
        if self._repeats_scroll(turn, command):
            self.emit("guard", cmd=command.id, gen=turn.gen, outcome="dropped", reason="repeated_scroll")
            self._control(turn, "done")
            return
        receipt = await self.executor.submit(command)
        reason, _, typed = receipt.reason.partition(" typed=")
        owner = self._owner(turn)
        if typed and owner:  # stopped part way: the model has to know
            text = command.args[0]
            owner.history.append(
                f"type {command.target} {json.dumps(text[: int(typed)])}"
                f"  (stopped after {typed} of {len(text)} characters)"
            )
        if receipt.outcome == "executed":
            # recorded even if the intent changed meanwhile: it did happen
            if owner:
                owner.history.append(description)
                scroll = command.verb == "scroll"
                owner.scrolled = (turn.gen, command.args[0], command.target) if scroll else None
            turn.executed += 1
            turn.t_executed_ns = receipt.t_ns
            if owner:
                owner.retried = False
                owner.blocked = None
                owner.reasks = 0
        if turn.closed:
            return
        if receipt.outcome == "held":  # try again when the intent changes
            await self._intent_after(version, turn)
            return
        turn.queue.popleft()
        if receipt.outcome == "executed":
            return
        # dropped, or waiting for a confirmation: the rest of this call goes too
        self._stop_turn()
        if reason in BLOCKED_REASONS and self._blocked(turn, command, description, reason):
            pass
        elif reason in RECALL_REASONS:
            self.goal.force_image = reason == "patch_mismatch"
            self._trigger = "c"
        elif receipt.outcome == "needs_confirm":
            self.goal.active = False  # paused until the user answers
            expires = self.clock.now_ns() + self.config.confirm_window_ms * MS
            self._pending = _Pending(command, description, turn, self.goal, expires)
        elif reason == "user_override":
            self.goal.active = False  # paused
        elif reason == "late":
            self._retry(turn, "late")
        else:
            self._fail(reason)
        if self._trigger == "c" and reason in RECALL_REASONS:
            self._limit_reasks(turn)
        self._wake.set()

    def _limit_reasks(self, turn: _Turn) -> None:
        """Two asks in a row after drops are enough: the next one waits for a new settled screen."""
        goal = self.goal
        goal.reasks += 1
        if goal.reasks <= self.config.max_reasks:
            return
        self._trigger = "r"
        self._t_trigger_ns = self.clock.now_ns()
        self._seq_trigger = turn.snapshot.seq
        self.emit("guard", goal=goal.number, gen=turn.gen, outcome="waiting", reason="reask_limit")

    def _blocked(self, turn: _Turn, command: Command, description: str, reason: str) -> bool:
        """A covered or disabled target: ask again at once, with the command noted as not done.

        The model may close the popup that covers it. Only if it then has nothing to do (wait, done, none)
        is the element watched locally; see `_start_watch`.
        """
        goal = self._owner(turn)
        element = next((el for el in turn.snapshot.elements if el.id == command.target), None)
        if goal is not self.goal or element is None or self.elements is None:
            return False
        goal.blocked = element  # an answer of none or done to this is not an answer: the task is not done
        goal.history.append(f"{description}  (not done: target {reason})")
        if element.id in goal.recalled and self._start_watch(turn, force=True):
            return True  # the second time for this target: no call, watch it
        goal.recalled.add(element.id)
        self._trigger = "c"
        return True

    def _start_watch(self, turn: _Turn, force: bool = False) -> bool:
        """Nothing was done since the target was blocked: watch it locally, ask again once it can be used."""
        goal = self.goal
        element = goal.blocked
        if (
            not element
            or turn.goal != goal.number
            or turn.executed
            or goal.watches >= self.config.max_watches_per_goal
        ):
            return False
        goal.watches += 1
        self._trigger = "w"
        self._watched_ns = 0
        self._t_watch_ns = self.clock.now_ns()
        self._stop_watch()
        self._watch_task = asyncio.create_task(self._guarded("watch", self._poll(element), self._watch_over))
        self.emit("guard", goal=goal.number, gen=turn.gen, outcome="waiting", reason="target_blocked")
        return True

    async def _poll(self, element: Element) -> None:
        """Until the element can be reached again or is gone: the call loop is woken, it does the rest."""
        last = None
        while True:
            await self.clock.sleep(self.config.watch_poll_ms / 1000)
            try:
                found = await asyncio.wait_for(self.elements.locate(element), 0.3)
                status = found.status
            except Exception:  # a hanging or failing provider: the model decides
                status = "gone"
            if status != last:  # one event per change, not per look
                last = status
                self._emit_safely("watch", goal=self.goal.number, target=element.id, status=status)
            if status in ("same", "moved", "gone"):
                self._watch_over()
                return

    def _watch_over(self) -> None:
        """The target can be used again, or the watch has ended in some other way: the call loop goes on."""
        self._watched_ns = self.clock.now_ns()
        self._wake.set()

    def _emit_safely(self, ev: str, **extra) -> None:
        """A trace that refuses an event must not stop the work it describes."""
        try:
            self.emit(ev, **extra)
        except Exception:  # noqa: BLE001
            pass

    async def _guarded(self, name: str, work, on_failure=None) -> None:
        """A background task that dies says so in the trace; it never dies silently."""
        try:
            await work
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001
            self._emit_safely("task_failed", task=name, error=type(error).__name__)
            if on_failure:
                on_failure()

    async def _regret(self, turn: _Turn, command: Command) -> None:
        """Time to change one's mind: a normal command waits until `regret_ms` after the last speech.

        Speech again moves the time on, or changes the intent and closes the turn. The target is located
        later, when the command is submitted. Scrolling and hovering, and anything that follows in the same
        goal once the time has passed, are not held.
        """
        floor, noted = self.config.regret_ms * MS, False
        while command.verb in NORMAL_VERBS and floor > 0 and not turn.closed:
            self._sync_intent()
            intent = self.intents.get()
            left = (intent.t_last_speech_ns + floor - self.clock.now_ns()) if intent else 0
            if turn.closed or left <= 0:
                return
            if not noted:
                noted = True
                self.emit("guard", cmd=command.id, gen=turn.gen, outcome="waiting", reason="regret")
            self._work.clear()
            waiters = [
                asyncio.create_task(self._work.wait()),
                asyncio.create_task(self.clock.sleep(left / 1e9)),
            ]
            try:
                await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for waiter in waiters:
                    waiter.cancel()

    async def _intent_after(self, version: int, turn: _Turn) -> None:
        """Wait for a newer intent, or for the call to be given up."""
        while not turn.closed and self.intents.version <= version:
            self._work.clear()
            await self._work.wait()

    def _repeats_scroll(self, turn: _Turn, command: Command) -> bool:
        """A later call asking again for the scroll that already was the whole instruction."""
        done = self.goal.scrolled
        return (
            done is not None
            and command.verb == "scroll"
            and done[0] != turn.gen
            and done[1:] == (command.args[0], command.target)
            and ONE_SCROLL.fullmatch(normalise(turn.text)) is not None
        )

    def _control(self, turn: _Turn, verb: str) -> None:
        if verb in ("wait", "done", "none") and self.goal.blocked and not turn.executed:
            if self._start_watch(turn):
                self._stop_turn()
                self._wake.set()
                return
            if verb != "wait" and turn.goal == self.goal.number:
                verb = "wait"  # nothing has been done since the target was blocked, so the task is not over
                self.goal.blocked = None
        if verb == "look":
            if self.goal.looked or turn.with_image:  # a picture was there, or already asked for once
                self._stop_turn()
                self._fail("cannot_tell")
                return
            self.goal.looked = True
            self.goal.force_image = True
            self._trigger = "c"
        elif verb == "wait":
            self.goal.force_image = True
            self._trigger = "d"
            self._t_trigger_ns = self.clock.now_ns()
            self._seq_trigger = turn.snapshot.seq
        else:  # done, none
            self.goal.active = False
            if verb == "none" and self._suspended and turn.goal == self.goal.number:
                self._resume_suspended("none")
        self._stop_turn()
        self._wake.set()

    def _finish(self, turn: _Turn) -> None:
        """The stream has ended and every command has run."""
        if turn.closed:
            return
        if turn.executed:
            self._trigger = "b"
            self._t_trigger_ns = turn.t_executed_ns
        elif turn.error:
            self._call_failed(turn)
        else:  # nothing in the answer could be run
            self._fail("unparseable" if turn.unparsed else "no_commands")
        self._wake.set()

    # --- failures ---

    def _call_failed(self, turn: _Turn) -> None:
        """Retry a rate limit, server or network failure once; anything else ends the goal."""
        error = turn.error
        reason = str(error)
        transient = isinstance(error, httpx.HTTPError) or (
            isinstance(error, ModelError) and (error.status in (200, 429) or error.status >= 500)
        )  # 200: an error sent inside the stream
        wait_s = getattr(error, "retry_after_s", None) or 0
        limited = isinstance(error, BudgetExceeded) or (isinstance(error, ModelError) and error.status == 429)
        if limited and self._past_limit(turn, wait_s):
            return
        if transient and wait_s * 1000 <= self.config.max_retry_after_ms:
            self._retry(turn, reason, wait_s)
        else:
            self._fail(reason)

    def _past_limit(self, turn: _Turn, wait_s: float) -> bool:
        """Go on despite the rate limit: without the picture now, or else after a wait."""
        cfg = self.config
        snapshot = self.snapshots.get()
        if turn.with_image and cfg.text_when_limited and snapshot and snapshot.elements:
            self.goal.text_only = True
            self.goal.retry_at_ns = self.clock.now_ns()
            self._last_call_ns = None  # nothing to space out: the refused call produced nothing
        elif not self.goal.retried and wait_s * 1000 <= cfg.max_limit_wait_ms:
            self.goal.retried = True
            self.goal.force_image = turn.with_image
            self.goal.retry_at_ns = self.clock.now_ns() + round(wait_s * 1e9)
            self.emit(
                "guard",
                goal=turn.goal,
                gen=turn.gen,
                outcome="waiting",
                reason="rate_limit",
                wait_s=round(wait_s, 1),
            )
        else:
            return False
        self.goal.calls -= 1  # a refused call is not one of the goal's
        self._trigger = "e"
        return True

    def _retry(self, turn: _Turn, reason: str, wait_s: float = 0) -> None:
        if self.goal.retried:
            self._fail(reason)
            return
        self.goal.retried = True
        self.goal.force_image = turn.with_image  # the lost call's picture is still needed
        self.goal.retry_at_ns = self.clock.now_ns() + round(wait_s * 1e9)
        self._trigger = "e"

    def _fail(self, reason: str) -> None:
        self.goal.active = False
        self._trigger = None
        self.emit("goal_failed", goal=self.goal.number, gen=self.gen, reason=reason[:200])
        if self._suspended:  # we do not know what was said: doing nothing is the safe answer
            old, self._suspended = self._suspended.goal, None
            self.emit("goal_failed", goal=old.number, gen=self.gen, reason="suspended: " + reason[:150])

    # --- warm-up and waiting ---

    def _maybe_warm(self, intent: Intent) -> None:
        if intent.state != "SPEAKING" or intent.t_onset_ns == self._t_onset_seen:
            return
        self._t_onset_seen = intent.t_onset_ns
        now = self.clock.now_ns()
        snapshot = self.snapshots.get()
        recent = self._t_warm_ns is not None and now - self._t_warm_ns < self.config.warmup_gap_ms * MS
        busy = self._warm_task is not None and not self._warm_task.done()
        if snapshot is None or not snapshot.sendable or recent or busy:
            return
        self._t_warm_ns = now
        self._warm_task = asyncio.create_task(self._guarded("warm", self._warm(snapshot)))

    async def _warm(self, snapshot: Snapshot) -> None:
        image = await asyncio.to_thread(snapshot.frame.jpeg)
        request = build_request(snapshot, "", [], image, scene=self.scene)
        self.emit("warm_start", seq=snapshot.seq)
        with contextlib.suppress(BudgetExceeded, ModelError, httpx.HTTPError):
            await self.model.warm(request)
        self.emit("warm_end", seq=snapshot.seq)

    async def _sleep(self, seconds: float | None) -> None:
        """Until something happens, or for `seconds`."""
        if seconds is None:
            await self._wake.wait()
            return
        waiters = [asyncio.create_task(self._wake.wait()), asyncio.create_task(self.clock.sleep(seconds))]
        try:
            await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waiters:
                waiter.cancel()
