from bench.probe_look import ARMS, CASES, Page, jobs, request, score

KEYS = {"e1": "result-1", "e2": "result-2", "e3": None, "e4": "query"}
PAGE = Page(b"jpeg", (), KEYS)


def case(id):
    return next(c for c in CASES if c.id == id)


def test_the_right_element_is_a_hit_and_another_is_not():
    assert score(case("first-result"), PAGE, "click e1\ndone\n") == {"hit": True, "look": False}
    assert score(case("first-result"), PAGE, "click e2\ndone\n")["hit"] is False
    assert score(case("first-result"), PAGE, "click e3\n")["hit"] is False  # an element with no key
    assert score(case("first-result"), PAGE, "click e99\n")["hit"] is False


def test_the_verb_counts():
    assert score(case("first-result"), PAGE, "hover e1\n")["hit"] is False
    assert score(case("flights"), PAGE, 'type e4 "flights to London"\nkey enter\ndone\n')["hit"] is True
    assert score(case("flights"), PAGE, "click e4\n")["hit"] is False


def test_scroll_needs_the_right_direction():
    assert score(case("scroll-down"), PAGE, "scroll down\ndone\n")["hit"] is True
    assert score(case("scroll-down"), PAGE, "scroll down 5\n")["hit"] is True
    assert score(case("scroll-down"), PAGE, "scroll up\n")["hit"] is False


def test_a_request_for_the_picture_is_counted_apart_and_nonsense_is_a_miss():
    assert score(case("link"), PAGE, "look\n") == {"hit": False, "look": True}
    assert score(case("link"), PAGE, "") == {"hit": False, "look": False}
    assert score(case("link"), PAGE, "I think e1") == {"hit": False, "look": False}


def test_each_case_is_asked_with_and_without_the_picture_and_nothing_else_differs():
    assert len(jobs()) == 2 * len(CASES) == 16
    text, picture = (request(arm, case("link"), PAGE) for arm in ARMS)
    assert text.image is None and picture.image == b"jpeg"
    assert text.system == picture.system and text.context == picture.context
    assert text.instruction == picture.instruction == "Instruction: Click the link."
