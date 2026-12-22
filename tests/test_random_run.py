"""Seeded random runs of the real scheduler with the real executor and guards.

The screen, the speech, the model and the input device are fakes on one virtual clock. Each seed draws a
sequence of events (sentences, partials, corrections, stops, yes/no, window changes, targets that move or get
covered, slow, failed, limited, garbled and late answers), sometimes in the middle of a guard's lookup. Every
input event and every model call is checked against the rules below. A failure prints the seed and the last
events: `uv run pytest tests/test_random_run.py -k "seed-17"` repeats it exactly.

Always true:
- nothing is sent after a stop or cancel was published, and nothing of an older goal runs;
- nothing goes to a window that is not allowed;
- nothing irreversible runs without a yes to exactly that command;
- no model call starts without a goal, or on a cancel or an empty text;
- no picture and no element list comes from a snapshot that may not be sent;
- every goal ends.
"""

import asyncio
import random

import httpx
import pytest

from deskpilot.execute.executor import Executor
from deskpilot.execute.guards import SentFrames
from deskpilot.infer.client import ModelError
from deskpilot.infer.scheduler import MS, YES, Config, Scheduler
from deskpilot.state import Element, FrameRef, Intent, Located, Receipt, Rect, Slot, Snapshot, normalise

SEEDS = range(300)
STEPS = 70
ALLOWED = {"A", "B"}
NAMES = {"e1": "Save", "e2": "Cancel", "e3": "Send", "e4": "Message body", "e5": "Open", "e6": "Close"}
HOME = {"A": ("e1", "e2", "e3", "e4"), "B": ("e5", "e6")}
SENTENCES = [
    "click save",
    "send the mail",
    "scroll down a bit",
    "type hello in the message body",
    "open files",
    "press enter",
    "click cancel and then send it",
    "close the window",
]
CORRECTIONS = ["no scroll up", "actually click cancel", "i mean open calculator"]
NEARBY = ["what is for dinner", "pass me the salt", "mm hm"]
ANSWERS = [
    "click e1",
    "click e2",
    "click e3",
    "click e5",
    "click e99",
    "scroll down 3",
    "scroll up e1 2",
    'type e4 "hello there, this is a long enough text"',
    "key enter",
    "key ctrl+l",
    "key delete",
    'open "files"',
    'open "firefox"',
    "click_xy 220 110",
    "hover e2",
    "dblclick e1",
    "rclick e4",
    "wait",
    "look",
    "done",
    "none",
]
GARBLED = ["clck e1\n", "click\n", "click <e1\n", "###\n", "click e1", "scroll sideways\n", "\n"]


def say(text):
    return normalise(text)


class Clock:
    def __init__(self):
        self.t = 10_000 * MS
        self.sleepers = []

    def now_ns(self):
        return self.t

    async def sleep(self, seconds):
        future = asyncio.get_running_loop().create_future()
        self.sleepers.append((self.t + round(seconds * 1e9), future))
        await future


async def turns(n=40):
    for _ in range(n):
        await asyncio.sleep(0)


class World:
    """What is on the screen and what has been said, plus the record of what was sent where."""

    def __init__(self, seed, bypass=False):
        self.rng = random.Random(seed)
        self.clock = Clock()
        self.intents, self.snapshots, self.frames = Slot(), Slot(), SentFrames()
        self.active = "A"
        self.status = {}  # element id -> "same" | "moved" | "gone" | "covered" | "disabled"
        self.focus = None
        self.last_input = None
        self.pointer = (0, 0)
        self.seq = 0
        self.sent = {}  # seq -> sendable, for the pictures that were encoded
        self.log, self.bad = [], []
        self.opened = []
        self.model_open = 0
        self.calm = False  # the end of the run: answers are quick and plain
        # speech
        self.rev = self.goal = 0
        self.phase = "none"  # none | speaking | stable | final | idle
        self.words, self.shown, self.said, self.relation = [], 0, "", "new"
        self.onset = self.clock.t
        self.last = None
        self.cancelled = False
        self.asked = None  # (key, rev) of the command that needs a yes
        self.yes_for = None
        self.cmd = None
        self.hooks_left = 0
        self.executor = Executor(
            self.intents,
            self.snapshots,
            self,
            None,
            self,
            self.frames,
            match_patch=self.match,
            opener=self,
            emit=lambda ev, t_ns=None, **extra: None,
            clock=self.clock.now_ns,
        )
        self.spy = Bypass(self) if bypass else Spy(self)
        self.scheduler = Scheduler(
            self.intents,
            self.snapshots,
            Model(self),
            self.spy,
            emit=self.emitted,
            config=Config(),
            clock=self.clock,
            on_call=self.frames.add,
            elements=self,
        )
        self.failed = []
        self.screen()

    # --- bookkeeping

    def note(self, what):
        self.log.append(f"{(self.clock.t - 10_000 * MS) // MS:>7} ms  {what}")

    def violation(self, what):
        self.bad.append(what)
        self.note("VIOLATION " + what)

    def emitted(self, ev, t_ns=None, **extra):
        if ev == "goal_failed":
            self.failed.append(extra.get("reason"))

    # --- the screen

    def rect(self, id):
        base = {"e1": 0, "e2": 100, "e3": 200, "e4": 300, "e5": 0, "e6": 100}[id]
        shift = 500 if self.status.get(id) == "moved" else 0
        return Rect(base + shift, 100, 40, 20)

    def screen(self, settled=None):
        self.seq += 1
        settled = self.rng.random() < 0.6 if settled is None else settled
        allowed = self.active in ALLOWED
        if allowed:
            els = tuple(
                Element(i, f"fp-{i}", "cdp", "textbox" if i == "e4" else "button", NAMES[i], self.rect(i),
                        True, i == "e4", self.active)
                for i in HOME[self.active]
            )  # fmt: skip
        else:  # the contract says empty; a name that must never be sent makes a leak visible
            els = (Element("e90", "fp-90", "atspi", "button", "SECRET", Rect(0, 0, 9, 9), True, False, "X"),)
        seq = self.seq
        frame = FrameRef(1920, 1080, seq, lambda raw: f"jpeg{raw}".encode())
        snapshot = Snapshot(
            seq, self.clock.t, frame, els, self.active, "desktop", settled, allowed, self.active
        )
        self.sent[seq] = allowed
        self.snapshots.put(snapshot)

    def under(self, x, y):
        if self.active not in ALLOWED:
            return None
        for id in HOME[self.active]:
            r = self.rect(id)
            hidden = self.status.get(id) in ("gone", "covered")
            if not hidden and r.x <= x < r.x + r.w and r.y <= y < r.y + r.h:
                return id
        return None

    # ElementProvider

    async def list(self):
        return self.snapshots.get().elements

    async def locate(self, el):
        await asyncio.sleep(0)
        self.hook()
        if self.active not in ALLOWED or el.window != self.active:
            return Located("gone", None)
        status = self.status.get(el.id, "same")
        return Located(status, None if status == "gone" else self.rect(el.id))

    async def focused(self):
        await asyncio.sleep(0)
        self.hook()
        if self.active not in ALLOWED or self.focus is None:
            return None
        return next((el for el in self.snapshots.get().elements if el.id == self.focus), None)

    async def reaches(self, x, y):
        return self.active in ALLOWED and 0 <= x < 1920 and 0 <= y < 1080

    async def on_screen(self, x, y):
        return (x, y) if await self.reaches(x, y) else None

    # Takeover, PatchMatcher, Pointer, Opener

    def last_input_ns(self):
        return self.last_input

    async def match(self, then, now, x, y, size, search):
        return (x, y) if self.rng.random() < 0.8 else None

    async def position(self):
        return self.pointer

    async def open_app(self, name):
        if name not in ("files", "calculator"):
            raise ValueError("not allowed")
        self.opened.append(name)

    async def goto(self, url):
        raise ValueError("not a browser")

    # InputDevice: every call is checked

    def check(self, kind):
        cmd, intent = self.cmd, self.last
        if cmd is None:
            return self.violation(f"{kind} with no command")
        if cmd.goal != intent.goal:
            self.violation(f"{kind} of goal {cmd.goal} while the goal is {intent.goal}")
        if self.cancelled:
            self.violation(f"{kind} after a stop")
        if self.active not in ALLOWED:
            self.violation(f"{kind} while window {self.active} is active")

    def irreversible(self, kind, arg):
        if kind == "click" and self.under(*self.pointer) == "e3":
            return True
        return kind == "key" and arg.lower() in ("enter", "delete") and self.focus is None

    def judge(self, kind, arg=None):
        self.check(kind)
        if self.irreversible(kind, arg or ""):
            cmd = self.cmd
            if not (cmd.confirmed and self.yes_for == self.key(cmd)):
                self.violation(f"{kind} {arg} that needs a yes, confirmed={cmd.confirmed}")
            self.yes_for = None

    @staticmethod
    def key(cmd):
        return cmd.verb, cmd.args, cmd.target

    async def move(self, x, y):
        self.check("move")
        self.pointer = (x, y)
        self.note(f"move {x},{y}")

    async def click(self, button="left"):
        self.judge("click")
        self.note(f"click {button} on {self.under(*self.pointer)}")

    async def scroll(self, dx, dy):
        self.judge("scroll")
        self.note(f"scroll {dx},{dy}")

    async def text(self, text):
        self.judge("text")
        self.note(f"text {text!r}")

    async def press(self, combo):
        self.judge("key", combo)
        self.note(f"key {combo}")

    # --- speech, as a listener would publish it

    def publish(self, text, state, relation, *, bump=True, ready=False):
        self.rev += bump
        self.said, self.relation = text, relation
        intent = Intent(self.rev, self.goal, text, state, relation, self.onset, self.clock.t, ready)
        self.last = intent
        self.intents.put(intent)
        self.note(
            f"say rev={self.rev} goal={self.goal} {state} {relation} {text!r}{' ready' if ready else ''}"
        )
        heard = say(text)
        if relation == "cancels":
            self.cancelled, self.asked, self.yes_for = True, None, None
        elif bump and heard:
            self.cancelled = False
        if state == "FINAL" and self.asked and bump:
            if heard in YES and relation == "new":
                self.yes_for = self.asked[0]
            elif heard:
                self.asked = self.yes_for = None

    # --- the random events

    def event(self):
        if self.asked and self.rng.random() < 0.45:  # somebody was asked something: mostly they answer
            return self.e_answer()
        name = self.rng.choices(list(EVENTS), weights=[w for w, _ in EVENTS.values()])[0]
        getattr(self, "e_" + name)()

    def e_new(self):
        if self.phase == "speaking":
            return self.e_extend()
        self.words = self.rng.choice(SENTENCES).split()
        self.goal += 1
        self.onset = self.clock.t
        self.shown = min(len(self.words), self.rng.randrange(1, 3))
        self.phase = "speaking"
        self.publish(" ".join(self.words[: self.shown]), "SPEAKING", "new")

    def e_extend(self):
        if self.phase != "speaking":
            return self.e_new()
        self.shown = min(len(self.words), self.shown + 1)
        self.publish(" ".join(self.words[: self.shown]), "SPEAKING", "extends", ready=self.rng.random() < 0.3)

    def e_finish(self):
        if self.phase not in ("speaking", "stable"):
            return
        text = " ".join(self.words)
        state = "STABLE" if self.phase == "speaking" and self.rng.random() < 0.5 else "FINAL"
        self.phase = "stable" if state == "STABLE" else "final"
        self.publish(text, state, self.relation, bump=text != self.said)

    def e_idle(self):
        if self.phase == "final":
            self.phase = "idle"
            self.publish(self.said, "IDLE", self.relation, bump=False)

    def e_correct(self):
        self.goal += 1
        self.onset = self.clock.t
        self.phase = "final"
        self.publish(self.rng.choice(CORRECTIONS), "FINAL", "replaces")

    def e_stop(self):
        self.goal += 1
        self.onset = self.clock.t
        self.phase = "final"
        self.publish("stop", "FINAL", "cancels")

    def e_answer(self):  # yes or no to a question, or just a short sentence
        self.goal += 1
        self.onset = self.clock.t
        self.phase = "final"
        text = self.rng.choice(
            ["yes", "yes", "yes", "go ahead", "no", "yes but change the title first", "dont"]
        )
        self.publish(text, "FINAL", "new")

    def e_chatter(self):  # the pause decode found nothing after an early publish
        self.phase = "idle"
        self.publish("", "IDLE", "extends")

    def e_nearby(self):
        self.goal += 1
        self.onset = self.clock.t
        self.phase = "final"
        self.publish(self.rng.choice(NEARBY), "FINAL", "new")

    def e_window(self):
        self.active = self.rng.choice(["A", "A", "B", "X"])
        self.note(f"window -> {self.active}")
        self.screen(settled=False)

    def e_target(self):
        id = self.rng.choice(["e1", "e2", "e3", "e4", "e5", "e6"])
        self.status[id] = self.rng.choice(["same", "same", "moved", "gone", "covered", "disabled"])
        self.focus = self.rng.choice([None, None, "e4"])
        self.note(f"{id} is {self.status[id]}")
        self.screen()

    def e_screen(self):
        self.screen()

    def e_user(self):
        self.last_input = self.clock.t - self.rng.choice([0, 300, 900, 2000]) * MS
        self.note("the user touched the mouse")

    def hook(self):
        """Something happens while a guard is looking: a window moves, a stop is said."""
        if self.hooks_left > 0 and self.rng.random() < 0.15:
            self.hooks_left -= 1
            getattr(
                self,
                "e_" + self.rng.choice(["window", "target", "stop", "correct", "user", "new", "chatter"]),
            )()


EVENTS = {
    "new": (6, None),
    "extend": (4, None),
    "finish": (7, None),
    "idle": (3, None),
    "correct": (2, None),
    "stop": (2, None),
    "answer": (3, None),
    "chatter": (1, None),
    "nearby": (1, None),
    "window": (2, None),
    "target": (3, None),
    "screen": (3, None),
    "user": (1, None),
}


class Spy:
    """The real executor, told which command is running, and remembered what it asked a yes for."""

    def __init__(self, world):
        self.world = world

    async def submit(self, cmd):
        w = self.world
        w.cmd = cmd
        receipt = await w.executor.submit(cmd)
        w.cmd = None
        w.note(
            f"cmd {cmd.id} {cmd.verb} {cmd.args} {cmd.target} gen={cmd.gen} goal={cmd.goal}"
            f" -> {receipt.outcome} {receipt.reason}"
        )
        if receipt.outcome == "needs_confirm":
            w.asked = (w.key(cmd), w.last.rev)
            w.yes_for = None
        return receipt

    def cancel_before(self, gen):
        self.world.executor.cancel_before(gen)


class Bypass(Spy):
    """A broken executor that sends everything: the checks above must notice."""

    async def submit(self, cmd):
        w = self.world
        w.cmd = cmd
        if cmd.verb in ("click", "dblclick", "rclick", "type") and cmd.target in NAMES:
            await w.move(*w.pointer)
            await w.move(w.rect(cmd.target).x + 5, 110)
            await w.click()
        elif cmd.verb == "key":
            await w.press(cmd.args[0])
        elif cmd.verb == "scroll":
            await w.scroll(0, 1)
        w.cmd = None
        return Receipt(cmd.id, "executed", "", w.clock.now_ns())


class Device:
    def __init__(self, world):
        self.w = world

    async def move(self, x, y):
        await self.w.move(x, y)

    async def click(self, button="left"):
        await self.w.click(button)

    async def scroll(self, dx, dy):
        await self.w.scroll(dx, dy)

    async def key(self, combo):
        await self.w.press(combo)

    async def text(self, text):
        await self.w.text(text)


class Model:
    """Answers at once, slowly, not at all, or badly, as the seed decides."""

    def __init__(self, world):
        self.w = world

    async def warm(self, req):
        pass

    async def stream(self, req):
        w = self.w
        intent = w.last
        # a task put aside for a sentence that came to nothing may go on: its own words are what is asked
        empty = not say(intent.text) and not w.scheduler.goal.resumed
        if intent is None or intent.relation == "cancels" or empty:
            w.violation(f"a call started on {intent and intent.relation!r} {intent and intent.text!r}")
        if not w.scheduler.goal.active:
            w.violation("a call started without an active goal")
        if req.image is not None and not w.sent.get(int(req.image[4:] or 0), False):
            w.violation("a picture of a snapshot that may not be sent")
        if "SECRET" in req.context:
            w.violation("an element list of a snapshot that may not be sent")
        w.note(f"call {'with picture' if req.image else 'text only'}: {req.instruction[:60]!r}")
        w.model_open += 1
        try:
            plan = "plain" if w.calm else w.rng.choice(
                ["plain"] * 8 + ["slow", "late", "limit", "limit", "network", "garbled", "hang"]
            )  # fmt: skip
            if plan == "limit":
                raise ModelError(429, "limit", w.rng.choice([None, 0.4, 2.0, 12.0]))
            if plan == "network":
                raise httpx.ConnectError("down")
            if plan == "hang":
                await w.clock.sleep(20)  # the client's own read timeout
                raise httpx.ReadTimeout("no answer")
            if plan in ("slow", "late"):
                await w.clock.sleep(w.rng.uniform(1.0, 3.0) if plan == "slow" else w.rng.uniform(5.1, 9.0))
            if plan == "garbled":
                yield w.rng.choice(GARBLED)
            for line in self.lines(plan):
                await w.clock.sleep(w.rng.choice([0, 0.02, 0.08]))
                yield line + "\n"
        finally:
            w.model_open -= 1

    def lines(self, plan):
        w = self.w
        if w.calm:
            return ["done"]
        n = w.rng.choice([1, 1, 2, 3])
        out = [w.rng.choice(ANSWERS) for _ in range(n)]
        return out + (["done"] if w.rng.random() < 0.5 else [])


async def advance(w, ms):
    end = w.clock.t + ms * MS
    await turns()
    while due := [s for s in w.clock.sleepers if s[0] <= end and not s[1].done()]:
        when, future = min(due, key=lambda s: s[0])
        w.clock.t = max(w.clock.t, when)
        future.set_result(None)
        await turns()
    w.clock.t = end
    await turns()
    w.clock.sleepers = [s for s in w.clock.sleepers if not s[1].done()]


def idle(w):
    s = w.scheduler
    pending = [t for t in (s._stream_task, s._watch_task, s._encode_task) if t and not t.done()]
    # a question nobody answered may stay in memory until the next sentence: it expires and is harmless
    return not (s.goal.active or s._suspended or pending or w.model_open)


async def run_seed(seed, *, bypass=False, steps=STEPS):
    w = World(seed, bypass=bypass)
    w.executor.device = Device(w)
    w.hooks_left = 12
    task = asyncio.create_task(w.scheduler.run())
    try:
        for _ in range(steps):
            w.event()
            await advance(w, w.rng.choice([0, 10, 60, 160, 300, 700, 1500]))
            if task.done():
                task.result()
        # the end: a normal screen, plain answers, the user quiet; every goal must come to an end
        w.hooks_left = 0
        w.calm = True
        w.active, w.status, w.last_input = "A", {}, None
        w.screen(settled=True)
        if w.phase in ("speaking", "stable"):  # a sentence is not left open for ever
            w.phase = "final"
            w.publish(" ".join(w.words), "FINAL", w.relation, bump=" ".join(w.words) != w.said)
        waited = 0
        while not idle(w) and waited < 130_000:
            await advance(w, 500)
            if waited % 3_000 == 0:
                w.screen(settled=True)
            waited += 500
            if task.done():
                task.result()
        if not idle(w):
            s = w.scheduler
            w.violation(
                f"a goal never ended: goal={s.goal.number} active={s.goal.active}"
                f" suspended={bool(s._suspended)}"
            )
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    return w


@pytest.fixture(autouse=True)
def inline_threads(monkeypatch):
    """The encode runs on the loop, so that a seed always gives the same run."""

    async def inline(fn, *args):
        return fn(*args)

    monkeypatch.setattr("deskpilot.infer.scheduler.asyncio.to_thread", inline)


def report(seed, w):
    tail = "\n".join(w.log[-40:])
    return (
        f"seed {seed}: {len(w.bad)} violations\n"
        + "\n".join(dict.fromkeys(w.bad))
        + f"\n--- last events\n{tail}"
    )


@pytest.mark.parametrize("seed", SEEDS, ids=lambda s: f"seed-{s}")
async def test_the_rules_hold(seed):
    w = await run_seed(seed)
    assert not w.bad, report(seed, w)


async def test_a_seed_gives_the_same_run_twice():
    first, second = await run_seed(3), await run_seed(3)
    assert first.log == second.log and len(first.log) > 30


async def test_the_checks_notice_an_executor_without_guards():
    """Without this the run above could pass because nothing is watching."""
    caught = 0
    for seed in range(6):
        w = await run_seed(seed, bypass=True)
        caught += bool(w.bad)
    assert caught >= 4


async def test_the_runs_do_things():
    """Not all seeds end with nothing done: clicks, scrolls, typing, questions and stops all happen."""
    seen = set()
    for seed in range(10):
        w = await run_seed(seed)
        for line in w.log:
            for word in ("click", "scroll", "text", "key", "needs_confirm", "dropped", "executed", "cancels"):
                if word in line:
                    seen.add(word)
    assert seen == {"click", "scroll", "text", "key", "needs_confirm", "dropped", "executed", "cancels"}
