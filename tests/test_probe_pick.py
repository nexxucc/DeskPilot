"""Scoring rules of the target-picking probe, on a made-up page (no browser, no calls)."""

from bench import probe_pick as pick
from deskpilot.state import Element, Rect


def page(*keys: str) -> pick.Page:
    elements = tuple(
        Element(f"e{i}", f"fp{i}", "cdp", "button", key, Rect(100 * i, 200, 80, 30), True, False, "w")
        for i, key in enumerate(keys, 1)
    )
    return pick.Page(b"", elements, {f"e{i}": key for i, key in enumerate(keys, 1)})


def test_an_id_hit_is_the_target_clicked_first():
    case = pick.Case("c", "p", "say", "b")
    assert pick.score("ids", case, page("a", "b"), "click e2\ndone")["hit"]
    for wrong in ("click e1\ndone", "click e1\nclick e2", "hover e2", "none", ""):
        assert not pick.score("ids", case, page("a", "b"), wrong)["hit"], wrong


def test_coordinates_are_scored_as_pixels_and_as_thousandths():
    case = pick.Case("c", "p", "say", "b")  # b covers x 200..280, y 200..230
    assert pick.score("xy", case, page("a", "b"), "click_xy 240 215") == {"hit": True, "hit_1000": False}
    assert pick.score("xy", case, page("a", "b"), "click_xy 188 299") == {"hit": False, "hit_1000": True}
    assert pick.score("xy", case, page("a", "b"), "click e2") == {"hit": False, "hit_1000": False}


def test_a_correction_needs_exactly_the_last_wish():
    cancel = pick.Case("c", "p", "say", commands=("none",))
    assert pick.score("ids", cancel, page("a"), "none\ndone")["hit"]
    assert not pick.score("ids", cancel, page("a"), "click e1\nnone")["hit"]
    up = pick.Case("c", "p", "say", commands=("scroll up",))
    assert pick.score("ids", up, page("a"), "scroll up 3")["hit"]
    assert not pick.score("ids", up, page("a"), "scroll down\nscroll up")["hit"]
    other = pick.Case("c", "p", "say", commands=("click @b",))
    assert pick.score("ids", other, page("a", "b"), "click e2")["hit"]


def test_the_run_costs_no_more_than_forty_calls():
    assert len(pick.jobs()) == 40
