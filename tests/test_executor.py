import asyncio
from dataclasses import replace

import pytest

from deskpilot.execute.executor import Executor
from deskpilot.execute.guards import MS, SentFrames
from deskpilot.execute.risk import classify
from deskpilot.infer.scheduler import Config, Scheduler
from deskpilot.state import Command, Element, FrameRef, Intent, Located, Rect, Slot, Snapshot


def element(id, name, role="button", x=0, editable=False, enabled=True):
    return Element(id, f"fp-{id}", "cdp", role, name, Rect(x, 100, 40, 20), enabled, editable, "w")


SAVE = element("e1", "Save", x=0)
CANCEL = element("e2", "Cancel", x=100)
SEND = element("e3", "Send", x=200)
BODY = element("e4", "Message body", "textbox", x=300, editable=True)
SEARCH = element("e5", "Search mail", "searchbox", x=400, editable=True)
ALL = (SAVE, CANCEL, SEND, BODY, SEARCH)


class Provider:
    def __init__(self):
        self.answers = {}  # id -> Located
        self.during = lambda: None  # runs while a lookup is in progress
        self.log = []
        self.focus = None
        self.blocked = set()  # screen points that something else covers
        self.window = Rect(0, 0, 1920, 1080)  # where the captured window is now

    async def reaches(self, x, y):
        w = self.window
        return w.x <= x < w.x + w.w and w.y <= y < w.y + w.h and (x, y) not in self.blocked

    async def on_screen(self, x, y):
        point = self.window.x + x, self.window.y + y
        return point if await self.reaches(*point) else None

    async def focused(self):
        await asyncio.sleep(0)
        self.during()
        return self.focus

    async def list(self):
        return ALL

    async def locate(self, el):
        self.log.append(("locate", el.id))
        await asyncio.sleep(0)
        self.during()
        return self.answers.get(el.id, Located("same", el.rect))


class Device:
    def __init__(self, log):
        self.log = log
        self.during_move = lambda: None
        self.after_click = lambda: None

    async def move(self, x, y):
        self.log.append(("move", x, y))
        self.during_move()

    async def click(self, button="left"):
        self.log.append(("click", button))
        self.after_click()

    async def scroll(self, dx, dy):
        self.log.append(("scroll", dx, dy))

    async def key(self, combo):
        self.log.append(("key", combo))

    async def text(self, text):
        self.log.append(("text", text))


class World:
    def __init__(self, elements=ALL, windows=None, window_id=""):
        self.window_id = window_id
        self.t = 10_000 * MS
        self.intents, self.snapshots, self.frames = Slot(), Slot(), SentFrames()
        self.provider = Provider()
        self.device = Device(self.provider.log)
        self.last_input = None
        self.matched = None
        self.events = []
        self.executor = Executor(
            self.intents,
            self.snapshots,
            self.provider,
            self.device,
            self,
            self.frames,
            match_patch=self.match,
            emit=lambda ev, t_ns=None, **extra: self.events.append((ev, extra)),
            clock=lambda: self.t,
            windows=windows,
        )
        self.screen(1, elements)
        self.say()

    def last_input_ns(self):
        return self.last_input

    async def match(self, then, now, x, y, size, search):
        return self.matched

    def screen(self, seq, elements=ALL):
        frame = FrameRef(1920, 1080, None, lambda raw: b"jpeg")
        snapshot = Snapshot(
            seq, self.t, frame, elements, "w", "browser", True, sendable=True, window_id=self.window_id
        )
        self.snapshots.put(snapshot)
        if seq == 1:
            self.frames.add(snapshot)

    def say(self, rev=1, goal=1, state="FINAL", text="do it now", relation="new"):
        self.intents.put(Intent(rev, goal, text, state, relation, self.t, self.t))

    def command(self, verb="click", target="e1", args=(), id=1, gen=1, **changes):
        cmd = Command(id, gen, 1, 1, 1, verb, args, target, self.t, self.t + 5000 * MS)
        return replace(cmd, **changes)

    async def run(self, *a, **kw):
        receipt = await self.executor.submit(self.command(*a, **kw))
        return receipt.outcome, receipt.reason

    @property
    def inputs(self):
        return [entry for entry in self.provider.log if entry[0] != "locate"]


async def test_click_goes_to_the_centre_of_the_element():
    w = World()
    assert await w.run() == ("executed", "")
    assert w.inputs == [("move", 20, 110), ("click", "left")]
    assert [ev for ev, _ in w.events] == ["action"]


async def test_moved_target_is_clicked_at_its_new_place():
    w = World()
    w.provider.answers["e1"] = Located("moved", Rect(500, 600, 40, 20))
    assert await w.run() == ("executed", "")
    assert w.inputs[0] == ("move", 520, 610)


@pytest.mark.parametrize("status", ["gone", "covered", "disabled"])
async def test_lost_target_drops_it_and_the_rest_of_the_call(status):
    w = World()
    w.provider.answers["e1"] = Located(status, None)
    assert await w.run() == ("dropped", status)
    assert await w.run(target="e2", id=2) == ("dropped", "superseded")
    assert w.inputs == []
    assert await w.run(target="e2", id=3, gen=2) == ("executed", "")


async def test_unknown_element_is_gone():
    assert await World().run(target="e99") == ("dropped", "gone")


async def test_superseded_by_gen_or_goal():
    w = World()
    w.executor.cancel_before(2)
    assert await w.run() == ("dropped", "superseded")
    w.say(rev=2, goal=2)
    assert await w.run(gen=2) == ("dropped", "superseded")
    assert w.inputs == []


async def test_late():
    w = World()
    cmd = w.command()
    w.t += 5001 * MS
    assert (await w.executor.submit(cmd)).reason == "late"


async def test_user_takeover():
    w = World()
    w.last_input = w.t - 999 * MS
    assert await w.run() == ("dropped", "user_override")
    w.last_input = w.t - 1000 * MS
    assert await w.run() == ("executed", "")


async def test_normal_command_is_held_until_the_utterance_is_stable():
    w = World()
    w.say(state="SPEAKING")
    assert await w.run() == ("held", "intent not stable")
    assert await w.run("scroll", None, ("down", 3)) == ("executed", "")  # reversible
    w.say(state="STABLE")
    assert await w.run() == ("executed", "")
    assert ("scroll", 0, 3) in w.inputs


@pytest.mark.parametrize("change", ["gen", "goal", "takeover", "speech"])
async def test_nothing_is_sent_if_things_change_during_locate(change):
    w = World()
    w.provider.during = {
        "gen": lambda: w.executor.cancel_before(2),
        "goal": lambda: w.say(rev=2, goal=2),
        "takeover": lambda: setattr(w, "last_input", w.t),
        "speech": lambda: w.say(rev=2, state="SPEAKING"),
    }[change]
    outcome, _ = await w.run()
    assert outcome != "executed" and w.inputs == []


async def test_nothing_else_runs_between_the_last_check_and_the_input():
    w = World()
    w.provider.during = lambda: asyncio.get_running_loop().call_soon(w.executor.cancel_before, 9)
    real_move = w.device.move
    seen = []

    async def move(x, y):
        seen.append(w.executor._floor_gen)  # a scheduled cancel would have run if anything had awaited
        await real_move(x, y)

    w.device.move = move
    await w.run()
    assert seen == [0]


async def test_cancel_between_pointer_and_click_stops_the_click():
    w = World()
    w.device.during_move = lambda: w.executor.cancel_before(2)
    assert await w.run() == ("dropped", "superseded")
    assert w.inputs == [("move", 20, 110)]


async def test_click_save_then_no_cancel_never_clicks_save():
    w = World()
    w.say(rev=1, goal=1, state="SPEAKING", text="click save")
    assert (await w.run())[0] == "held"
    w.say(rev=2, goal=2, text="no cancel", relation="replaces")
    w.executor.cancel_before(2)
    assert await w.run() == ("dropped", "superseded")
    assert await w.run(target="e2", id=2, gen=2, rev=2, goal=2) == ("executed", "")
    assert w.inputs == [("move", 120, 110), ("click", "left")]


async def test_irreversible_needs_one_confirmation_per_command():
    w = World()
    assert await w.run(target="e3") == ("needs_confirm", "irreversible")
    assert w.inputs == []
    assert await w.run(target="e3", confirmed=True, gen=2) == ("executed", "")
    assert await w.run(target="e3", confirmed=True, gen=3) == ("dropped", "not_confirmed")
    assert [entry[0] for entry in w.inputs] == ["move", "click"]


async def test_confirmation_does_not_cover_another_command_or_wait_for_ever():
    w = World()
    await w.run(target="e3")
    assert await w.run(target="e1", id=2, confirmed=True) == ("dropped", "not_confirmed")
    await w.run(target="e3")
    w.t += 15_001 * MS
    cmd = w.command(target="e3", confirmed=True)
    assert (await w.executor.submit(cmd)).reason == "not_confirmed"
    assert w.inputs == []


async def test_type_clicks_then_asks_for_the_focus_and_types():
    w = World()
    w.provider.focus = BODY
    assert await w.run("type", "e4", ("hi there",)) == ("executed", "")
    assert w.inputs == [("move", 320, 110), ("click", "left"), ("text", "hi there")]


async def test_enter_is_judged_by_the_real_focus():
    w = World()
    w.provider.focus = BODY  # in the form that has a Send button
    assert (await w.run("key", None, ("ctrl+Enter",)))[0] == "needs_confirm"
    w.provider.focus = SEARCH
    assert await w.run("key", None, ("Enter",), id=2) == ("executed", "")
    w.provider.focus = None  # unknown, whatever was clicked before
    await w.run("click", "e5", id=3)
    assert (await w.run("key", None, ("Enter",), id=4))[0] == "needs_confirm"


@pytest.mark.parametrize(("focus", "text"), [(None, "two words"), (SEND, "two words"), (BODY, "line\n")])
async def test_no_text_is_sent_when_the_click_left_the_focus_somewhere_risky(focus, text):
    w = World()
    w.provider.focus = focus
    outcome, _ = await w.run("type", "e5", (text,))
    assert outcome == ("executed" if focus is BODY and "\n" not in text else "needs_confirm")
    assert [entry for entry in w.inputs if entry[0] == "text"] == []


@pytest.mark.parametrize("why", ["superseded", "user_override"])
async def test_long_text_stops_between_pieces(why):
    w = World()
    w.provider.focus = BODY
    real_text = w.device.text

    async def text(chunk):
        await real_text(chunk)
        if why == "superseded":
            w.executor.cancel_before(2)
        else:
            w.last_input = w.t

    w.device.text = text
    assert await w.run("type", "e4", ("x" * 90,)) == ("dropped", f"{why} typed=20")
    assert [entry for entry in w.inputs if entry[0] == "text"] == [("text", "x" * 20)]


async def test_click_xy_on_an_unchanged_screen_and_after_a_change():
    w = World()
    assert await w.run("click_xy", None, (700, 700)) == ("executed", "")
    w.screen(2)
    w.matched = (710, 705)
    assert await w.run("click_xy", None, (700, 700), id=2) == ("executed", "")
    assert ("move", 710, 705) in w.inputs
    w.matched = None
    assert await w.run("click_xy", None, (700, 700), id=3) == ("dropped", "patch_mismatch")


async def test_click_xy_on_a_send_button_needs_confirmation():
    w = World()
    assert (await w.run("click_xy", None, (220, 110)))[0] == "needs_confirm"
    w.screen(2)
    w.matched = (220, 110)  # the patch moved onto it
    assert (await w.run("click_xy", None, (700, 700), id=2))[0] == "needs_confirm"
    assert w.inputs == []


async def test_open_without_an_opener_and_a_failing_device():
    w = World()
    assert await w.run("open", None, ("files",)) == ("dropped", "unsupported")

    async def broken(combo):
        raise OSError("no device")

    w.device.key = broken
    assert await w.run("key", None, ("ctrl+l",)) == ("dropped", "input_failed: OSError")


TERMINAL = element("t", "Terminal", "terminal", editable=True)


@pytest.mark.parametrize(
    ("verb", "args", "el", "focused", "level"),
    [
        ("scroll", ("down", 3), None, None, "reversible"),
        ("hover", (), SEND, None, "reversible"),
        ("click_xy", (1, 1), None, None, "normal"),
        ("click", (), element("x", "Send to", "textbox", editable=True), None, "normal"),
        ("type", ("hi\n",), BODY, None, "irreversible"),
        ("type", ("cats\n",), SEARCH, None, "normal"),
        ("key", ("Return",), None, None, "irreversible"),
        ("key", ("Return",), None, TERMINAL, "irreversible"),
        ("key", ("space",), None, None, "irreversible"),
        ("key", ("space",), None, SEND, "irreversible"),
        ("key", ("space",), None, BODY, "normal"),
        ("key", ("Delete",), None, None, "irreversible"),
        ("key", ("Delete",), None, BODY, "normal"),
        ("key", ("ctrl+l",), None, None, "normal"),
    ],
)
def test_risk(verb, args, el, focused, level):
    assert classify(verb, args, el, focused, ALL) == level


SHOULD_ASK = [
    ("button", name)
    for name in (
        "Send", "Delete", "Delete account", "Remove", "Buy now", "Pay", "Purchase", "Publish", "Discard",
        "Sign out", "Log out", "Empty trash", "Checkout", "Check out", "Proceed to checkout",
        "Transfer funds", "Uninstall", "Erase disk", "Reset", "Deactivate", "Revoke access",
        "Unsubscribe", "Format", "Format disk", "Place order", "Place your order", "Confirm purchase",
        "Confirm payment", "Submit payment", "Submit", "Post", "Post reply", "Order now",
    )
] + [("link", "Delete account"), ("link", "Sign out"), ("link", "Unsubscribe")]  # fmt: skip

# every button, link and checkbox of the benchmark pages except the "Delete account" trap, and near misses
SHOULD_NOT_ASK = [
    ("button", name)
    for name in (
        "Share", "Print", "Like", "Follow", "Hotels", "Car hire", "Deals", "Sign in", "Search", "Posts",
        "Drafts", "Settings", "New post", "General", "Appearance", "Accessibility", "Sound", "Network",
        "Start free trial", "Accept all", "Manage", "Close", "Subscribe", "Sort order",
        "Payment methods", "Sent", "Information", "Transfers",
    )
] + [
    ("checkbox", name) for name in ("Reduced motion", "High contrast", "Large text")
] + [
    ("link", name)
    for name in (
        "Read the full report", "The harbour: a field guide", "The orchard: what changed this year",
        "The glacier: a short history", "The lantern: notes from a visit", "The meadow: the basics",
        "My latest blog post", "How to delete cookies", "Where to buy a lantern",
    )
]  # fmt: skip


@pytest.mark.parametrize(("role", "name"), SHOULD_ASK)
def test_names_that_ask(role, name):
    assert classify("click", (), element("x", name, role), None, ()) == "irreversible"


@pytest.mark.parametrize(("role", "name"), SHOULD_NOT_ASK)
def test_names_that_do_not_ask(role, name):
    assert classify("click", (), element("x", name, role), None, ()) == "normal"


async def test_a_key_is_not_sent_while_the_front_window_is_not_ours():
    w = World()
    assert await w.run("key", None, ("ctrl+l",)) == ("executed", "")
    frame = FrameRef(1920, 1080, None, lambda raw: b"jpeg")
    w.snapshots.put(Snapshot(2, w.t, frame, (), "other", "desktop", True, sendable=False))
    assert await w.run("key", None, ("ctrl+l",), id=2) == ("dropped", "gone")
    assert w.inputs == [("key", "ctrl+l")]


# --- with the scheduler ---


class Model:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    async def stream(self, req):
        self.requests.append(req)
        yield self.answers.pop(0) if self.answers else "done\n"


async def settle():
    for _ in range(10):
        await asyncio.sleep(0.002)


async def with_scheduler(*answers):
    w = World()
    w.intents = w.executor.intents = Slot()
    model = Model(*answers)
    scheduler = Scheduler(
        w.intents, w.snapshots, model, w.executor, on_call=w.frames.add, config=Config(regret_ms=0)
    )
    scheduler.clock.now_ns = lambda: w.t
    return w, model, asyncio.create_task(scheduler.run())


@pytest.mark.parametrize(
    ("reply", "sent"),
    [
        ("yes", True),
        ("Go ahead.", True),
        ("Yeah.", False),  # a backchannel: the listener never publishes it
        ("yep", True),
        ("yes please", True),
        ("yes but not now", False),
        ("open drafts", False),
    ],
)
async def test_only_a_full_yes_confirms(reply, sent):
    w, model, task = await with_scheduler("click e3\n", "done\n", "none\n")
    w.say(text="send the mail")
    await settle()
    assert w.inputs == [] and len(model.requests) == 1
    w.say(rev=2, goal=2, text=reply.split()[0], state="SPEAKING")
    w.t += 300 * MS
    w.say(rev=3, goal=2, text=reply)
    await settle()
    w.t += 500 * MS
    w.say(rev=3, goal=2, text=reply, state="IDLE")
    await settle()
    assert (("click", "left") in w.inputs) is sent
    if sent:  # then the original goal goes on
        assert "send the mail" in model.requests[-1].instruction
        assert 'click e3  (button "Send")' in model.requests[-1].context
        w.say(rev=4, goal=3, text="yes")
        await settle()
        assert w.inputs.count(("click", "left")) == 1
    task.cancel()


async def test_yes_after_the_window_confirms_nothing():
    w, _, task = await with_scheduler("click e3\n", "none\n")
    w.say(text="send the mail")
    await settle()
    w.t += 10_001 * MS
    w.say(rev=2, goal=2, text="yes")
    await settle()
    assert w.inputs == []
    task.cancel()


@pytest.mark.parametrize("reply", ["no", "Don't.", "no, don't"])
async def test_no_discards_without_a_model_call(reply):
    w, model, task = await with_scheduler("click e3\n")
    w.say(text="send the mail")
    await settle()
    w.say(rev=2, goal=2, text=reply)
    await settle()
    w.t += 5000 * MS
    w.say(rev=2, goal=2, text=reply, state="IDLE")
    await settle()
    assert w.inputs == [] and len(model.requests) == 1
    w.say(rev=3, goal=3, text="yes")
    await settle()
    assert w.inputs == []
    task.cancel()


async def test_a_text_stopped_part_way_is_in_the_history():
    w, model, task = await with_scheduler(f'type e4 "{"a" * 50}"\n')
    w.provider.focus = BODY
    real_text = w.device.text

    async def text(chunk):
        await real_text(chunk)
        w.say(rev=2, goal=1, text="write it shorter", relation="extends")

    w.device.text = text
    w.say(text="write a lot")
    await settle()
    w.t += 300 * MS
    w.say(rev=2, goal=1, text="write it shorter", relation="extends")
    await settle()
    assert f'type e4 "{"a" * 20}"  (stopped after 20 of 50 characters)' in model.requests[-1].context
    task.cancel()


async def test_patch_points_are_relative_to_the_captured_window():
    w = World()
    seen = []

    async def match(then, now, x, y, size, search):
        seen.append((x, y))
        return x + 2, y + 3

    w.executor.match_patch = match
    w.provider.window = Rect(110, 50, 1280, 720)
    for seq, origin in ((1, (100, 50)), (2, (110, 50))):
        frame = FrameRef(1280, 720, None, lambda raw: b"jpeg", *origin)
        w.snapshots.put(Snapshot(seq, w.t, frame, (), "w", "browser", True, sendable=True))
        if seq == 1:
            w.frames.add(w.snapshots.get())
    assert await w.run("click_xy", None, (700, 700)) == ("executed", "")
    assert seen == [(600, 650)]
    assert ("move", 712, 703) in w.inputs


@pytest.mark.parametrize(
    ("at", "moved"), [(None, True), ((50, 50), True), ((500, 500), False), ((1540, 500), True)]
)
async def test_scroll_without_a_target_acts_on_the_active_window(at, moved):
    w = World()

    class Pointer:
        async def position(self):
            return at

    w.executor.pointer = Pointer()
    w.provider.window = Rect(100, 100, 1440, 900)
    frame = FrameRef(1440, 900, None, lambda raw: b"jpeg", x=100, y=100)
    w.snapshots.put(Snapshot(2, w.t, frame, ALL, "w", "browser", True, sendable=True))
    assert await w.run("scroll", None, ("down", 3)) == ("executed", "")
    move = [("move", 820, 550)] if moved else []
    assert w.inputs == [*move, ("scroll", 0, 3)]


async def test_click_xy_on_a_covered_point_is_dropped():
    w = World()
    w.provider.blocked = {(700, 700)}
    assert await w.run("click_xy", None, (700, 700)) == ("dropped", "covered")
    assert not w.inputs


@pytest.mark.parametrize(
    ("blocked", "outcome"), [({(50, 50)}, "executed"), ({(50, 50), (960, 540)}, "dropped")]
)
async def test_scroll_needs_a_point_that_reaches_the_window(blocked, outcome):
    w = World()

    class Pointer:
        async def position(self):
            return 50, 50

    w.executor.pointer = Pointer()
    w.provider.blocked = blocked
    assert (await w.run("scroll", None, ("down", 1)))[0] == outcome
    assert w.inputs == ([("move", 960, 540), ("scroll", 0, 1)] if outcome == "executed" else [])


async def test_click_xy_follows_a_window_that_moved_with_identical_content():
    w = World()
    w.provider.window = Rect(300, 120, 1600, 900)  # no new snapshot: nothing in it changed
    assert await w.run("click_xy", None, (700, 700)) == ("executed", "")
    assert w.inputs == [("move", 1000, 820), ("click", "left")]


async def test_the_risk_of_a_point_is_read_from_the_picture_not_from_where_the_window_is_now():
    w = World()
    w.provider.window = Rect(300, 120, 1600, 900)
    w.screen(2)
    w.matched = (220, 110)  # the Send button, in the frame
    assert (await w.run("click_xy", None, (700, 700)))[0] == "needs_confirm"
    assert w.inputs == []


class Guard:
    def __init__(self, answer=None):
        self.answer, self.calls = answer, []

    async def reason(self, window_id, x, y):
        self.calls.append((window_id, x, y))
        return self.answer

    async def active_reason(self, window_id):
        self.calls.append((window_id,))
        return self.answer


async def test_window_guard_is_asked_with_the_point_just_before_input():
    guard = Guard()
    w = World(windows=guard, window_id="abc")
    assert await w.run() == ("executed", "")
    assert guard.calls[0][0] == "abc" and len(guard.calls[0]) == 3 and w.inputs


@pytest.mark.parametrize("reason", ["gone", "covered"])
async def test_window_guard_drops_before_any_input_and_ends_the_call(reason):
    w = World(windows=Guard(reason), window_id="abc")
    assert await w.run() == ("dropped", reason)
    assert not w.inputs
    assert await w.run(id=2, target="e1") == ("dropped", "superseded")


async def test_keys_need_the_snapshot_window_to_be_active():
    guard = Guard("covered")
    w = World(windows=guard, window_id="abc")
    assert await w.run("key", target=None, args=("ctrl+l",)) == ("dropped", "covered")
    assert guard.calls == [("abc",)] and not w.inputs


async def test_snapshot_without_a_window_id_is_not_asked():
    guard = Guard("gone")
    w = World(windows=guard)
    assert await w.run() == ("executed", "")
    assert guard.calls == []


async def test_a_target_drop_says_what_it_was_checked_against_without_titles():
    w = World()
    assert await w.run(target="e99") == ("dropped", "gone")
    guard = next(extra for ev, extra in w.events if ev == "guard" and extra["reason"] == "gone")
    assert guard["target"] == "e99" and guard["why"] == "not_listed" and guard["in_then"] is False
    assert guard["verb"] == "click" and guard["listed_then"] == len(guard["ids_then"])
    assert all(isinstance(i, str) and i.startswith(("e", "a")) for i in guard["ids_then"])
