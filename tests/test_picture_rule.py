"""The screenshot goes along only when the element list is not enough."""

import asyncio
import re

import pytest
from test_scheduler import Rig

from deskpilot.infer.parser import parse_line
from deskpilot.infer.prompt import SYSTEM, about_looks, build_request, has_usable_list, wants_image
from deskpilot.state import Element, FrameRef, Rect, Snapshot


def el(i, name="OK"):
    return Element(f"e{i}", f"fp{i}", "atspi", "button", name, Rect(10 * i, 10, 40, 20), True, False, "w")


FIVE = tuple(el(i, f"Button {i}") for i in range(5))


@pytest.mark.parametrize(
    "text",
    [
        "click the red button",
        "click the blue one",
        "open the picture",
        "click the icon",
        "click the button on the left",
        "press the one in the top corner",
        "click the logo",
        "which one looks like a trash can",
        "click the button next to save",
        "click the one below the title",
    ],
)
def test_instructions_about_looks_want_the_picture(text):
    assert about_looks(text)
    assert wants_image(call_index=1, elements=FIVE, force=False, instruction=text, policy="when_needed")


@pytest.mark.parametrize(
    "text", ["click save", "scroll down", "type hello in the search box", "open files", "click button 3"]
)
def test_other_instructions_go_without_it(text):
    assert not about_looks(text)
    assert not wants_image(call_index=0, elements=FIVE, force=False, instruction=text, policy="when_needed")


def test_no_usable_list_wants_the_picture():
    assert wants_image(call_index=1, elements=(), force=False, instruction="click save", policy="when_needed")
    assert not has_usable_list((el(1, "  "), el(2, "")))  # nothing with a name
    assert has_usable_list((el(1),))
    assert has_usable_list(FIVE)


def test_force_always_wants_it_and_always_policy_is_version_1():
    assert wants_image(
        call_index=3, elements=FIVE, force=True, instruction="click save", policy="when_needed"
    )
    assert wants_image(call_index=0, elements=FIVE, force=False, policy="always")
    assert not wants_image(call_index=1, elements=FIVE, force=False, policy="always")
    assert wants_image(call_index=1, elements=(), force=False, policy="always")


def test_look_is_a_command_without_arguments_and_the_prompt_knows_it():
    assert parse_line("look").verb == "look"
    assert parse_line("look e3").__class__.__name__ == "Unparsed"
    assert "look " in SYSTEM


class Desk(Rig):
    """The rig with a window of five named elements and the picture rule on."""

    def __init__(self, **config):
        super().__init__(image=config.pop("image", "when_needed"), **config)

    def screen(self, settled=False, sendable=True):
        self.seq += 1
        frame = FrameRef(1920, 1080, None, lambda raw: b"jpeg")
        self.snapshots.put(Snapshot(self.seq, self.clock.t, frame, FIVE, "w", "files", settled, sendable))


@pytest.fixture
async def rig(request):
    r = Desk(**getattr(request, "param", {}))
    task = asyncio.create_task(r.scheduler.run())
    r.screen()
    yield r
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def test_a_plain_instruction_is_sent_as_text_only(rig):
    rig.say("click button 2")
    await rig.advance(0)
    assert rig.model.requests[0].image is None
    assert [extra["mode"] for ev, extra in rig.events if ev == "call_start"] == ["text"]


async def test_an_instruction_about_looks_carries_the_picture(rig):
    rig.say("click the red one")
    await rig.advance(0)
    assert rig.model.requests[0].image == b"jpeg"


@pytest.mark.parametrize("rig", [{"image": "always"}], indirect=True)
async def test_with_always_the_first_call_carries_it(rig):
    rig.say("click button 2")
    await rig.advance(0)
    assert rig.model.requests[0].image == b"jpeg"


async def test_look_makes_one_new_call_with_the_picture(rig):
    rig.say("click the sad one")
    await rig.advance(0)
    assert rig.calls == 1 and rig.model.requests[0].image is None
    await rig.answer("look\n")
    await rig.advance(300)
    assert rig.calls == 2 and rig.model.requests[1].image == b"jpeg"
    assert rig.triggers() == ["a", "c"] and rig.executor.commands == []
    await rig.answer("click e2\ndone\n")
    assert [c.target for c in rig.executor.commands] == ["e2"]


async def test_look_is_possible_once_per_goal(rig):
    rig.say("click button 3 please")
    await rig.advance(0)
    await rig.answer("look\n")
    await rig.advance(300)
    await rig.answer("look\n")  # this call had the picture: there is nothing more to look at
    await rig.advance(2_000)
    assert rig.calls == 2 and rig.failures() == ["cannot_tell"]


async def test_a_dropped_patch_still_brings_the_picture(rig):
    rig.executor.outcomes = [("dropped", "patch_mismatch")]
    rig.say("click button 3 please")
    await rig.advance(0)
    await rig.answer("click e3\n")
    await rig.advance(300)
    assert rig.model.requests[1].image == b"jpeg"


async def test_the_picture_is_prepared_while_the_user_is_speaking(rig):
    rig.say("click the", state="SPEAKING")
    await rig.advance(0)
    assert rig.snapshots.get().frame.encoded


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("Open the Photos folder", ["Photos"]),
        ("open pictures", ["Pictures"]),
        ("scroll to the top", []),
        ("scroll to the bottom of the page", []),
        ("page down on the right", []),
        ("Click the Right button", ["Right"]),
        ("click the Red alert", ["Red alert"]),
    ],
)
def test_words_that_are_in_names_or_scrolling_are_not_looks(text, names):
    listed = tuple(el(i, n) for i, n in enumerate(names, 1))
    assert not about_looks(text, listed)


def test_a_look_word_that_no_name_explains_still_counts():
    assert about_looks("click the red one", (el(1, "Red alert"),))
    assert about_looks("open the picture on the left", (el(1, "Photos"),))
    assert not wants_image(
        call_index=0,
        elements=(el(1, "Photos"),),
        force=False,
        instruction="open photos",
        policy="when_needed",
    )


def test_a_terminal_element_is_a_usable_list_even_without_a_name():
    term = Element("e1", "fp", "atspi", "terminal", "", Rect(0, 0, 800, 600), True, True, "w")
    assert has_usable_list((term,))
    assert not wants_image(
        call_index=0, elements=(term,), force=False, instruction="type ls", policy="when_needed"
    )
    assert wants_image(
        call_index=0, elements=(term,), force=True, instruction="type ls", policy="when_needed"
    )


def native(i, name="OK", editable=False):
    return Element(f"a{i}", f"fp{i}", "atspi", "button", name, Rect(10 * i, 10, 40, 20), True, editable, "w")


def _request(elements):
    frame = FrameRef(1920, 1080, None, lambda raw: b"jpeg")
    snap = Snapshot(1, 0, frame, elements, "Calculator", "calc", True, True)
    return build_request(snap, "press seven", [], None)


def test_a_native_list_gets_a_id_examples_and_no_e_id_anywhere():
    request = _request(tuple(native(i, f"Key {i}") for i in (7, 3, 9, 1)))
    prompt = request.system + request.context + request.instruction
    assert "click a7" in request.system and "scroll down a9 5" in request.system
    assert not re.search(r"\be\d+\b", prompt)
    assert "exactly as listed" in request.system


def test_a_browser_list_keeps_e_id_examples_and_an_editable_one_for_type():
    elements = (
        el(5, "Home"),
        Element("e8", "f", "cdp", "textbox", "Search", Rect(1, 1, 5, 5), True, True, "w"),
    )
    system = _request(elements).system
    assert "click e5" in system and 'type e8 "hello"' in system
    assert not re.search(r"\ba\d+\b", system)


def test_an_empty_list_uses_the_default_examples():
    assert _request(()).system == SYSTEM
