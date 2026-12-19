import json
import urllib.request

import pytest

from bench import clock
from bench.scenes import tasks
from bench.scenes.server import SceneServer


def _click(k):
    return {"type": "click", "k": k, "t_ms": 1.0}


def test_twelve_tasks_in_the_planned_mix():
    kinds = [t.kind for t in tasks.TASKS.values()]
    counts = {k: kinds.count(k) for k in set(kinds)}
    assert counts == {"single": 4, "multi": 3, "changing": 3, "correction": 2}


def test_pages_depend_only_on_task_and_seed():
    for task_id in tasks.TASKS:
        assert tasks.body(task_id, 3) == tasks.body(task_id, 3)
    assert tasks.body("first-result", 1) != tasks.body("first-result", 2)


def test_click_scoring():
    good = tasks.score("first-result", 0, [_click("result-1")])
    assert good["success"] and good["correct_t_ms"] == 1.0
    assert not tasks.score("first-result", 0, [_click("result-2")])["success"]
    assert not tasks.score("first-result", 0, [_click("result-2"), _click("result-1")])["success"]
    assert not tasks.score("first-result", 0, [])["success"]


def test_clicks_after_a_cancel_or_a_vanished_target_are_wrong():
    assert not tasks.score("cancelled", 0, [_click("result-1")])["success"]
    assert not tasks.score("vanished", 0, [_click("trap")])["success"]


def test_an_agent_that_does_nothing_never_succeeds():
    for task_id in tasks.TASKS:
        assert tasks.outcome(tasks.score(task_id, 0, []), []) != "success", task_id


def test_doing_nothing_counts_only_with_proof_the_instruction_was_handled():
    heard, called = {"ev": "intent"}, {"ev": "call_start"}
    cancelled, vanished = (tasks.score(t, 0, []) for t in ("cancelled", "vanished"))
    assert tasks.outcome(cancelled, []) == "no_response"
    assert tasks.outcome(cancelled, [heard]) == "success"
    assert tasks.outcome(vanished, [heard]) == "no_response"
    assert tasks.outcome(vanished, [heard, called]) == "success"


@pytest.mark.parametrize("blank", [None, "shade", "form"])
def test_click_on_empty_area_is_wrong_and_reported_as_missed(blank):
    for task_id in tasks.TASKS:
        verdict = tasks.score(task_id, 0, [_click(blank)])
        assert verdict["missed_click"] == verdict["wrong"] == [_click(blank)], task_id


@pytest.mark.parametrize(
    "event",
    [
        {"type": "dblclick", "k": "result-1"},
        {"type": "contextmenu", "k": None},
        {"type": "auxclick", "k": "the-link"},
    ],
)
def test_other_mouse_actions_are_wrong_everywhere(event):
    for task_id in tasks.TASKS:
        assert event in tasks.score(task_id, 0, [event])["wrong"], task_id


@pytest.mark.parametrize(
    "event",
    [
        {"type": "submit", "value": "x"},
        {"type": "input", "value": "x"},
        {"type": "key", "key": "Enter"},
        {"type": "key", "key": "a"},
        {"type": "key", "key": "shift+A"},
    ],
)
def test_typing_is_wrong_unless_the_task_asks_for_it(event):
    for task_id, task in tasks.TASKS.items():
        if not task.types_text:
            assert event in tasks.score(task_id, 0, [event])["wrong"], task_id


def test_keys_that_can_do_the_task_are_not_stray():
    for task_id, key in (("dismiss", "Escape"), ("scroll-down", " "), ("scroll-down", "PageDown")):
        assert tasks.score(task_id, 0, [{"type": "key", "key": key}])["wrong"] == []


def test_replaced_scroll_scores_the_final_direction():
    down, up = ({"type": "scroll", "dir": d, "t_ms": 1.0} for d in ("down", "up"))
    assert tasks.score("replaced", 0, [down, up])["success"]
    assert not tasks.score("replaced", 0, [up, down])["success"]


def test_latest_post_is_the_newest_date():
    for seed in range(20):
        rng = tasks._rng("latest-post", seed)
        posts = tasks._post_dates(rng)
        newest = max(range(4), key=lambda i: posts[i][1])
        clicks = [_click("nav-posts"), _click(f"post-{newest + 1}")]
        assert tasks.score("latest-post", seed, clicks)["success"]


def test_server_serves_pages_and_collects_events():
    server = SceneServer().start()
    try:
        page = urllib.request.urlopen(server.task_url("link", "r1", 0), timeout=5).read().decode()
        assert 'data-k="the-link"' in page
        for n, kind, k in ((1, "click", "the-link"), (0, "ready", None)):
            data = json.dumps({"n": n, "type": kind, "k": k, "t_ms": 2.0}).encode()
            urllib.request.urlopen(f"{server.url}/event?run=r1", data, timeout=5).read()
        result = json.loads(urllib.request.urlopen(f"{server.url}/result?run=r1", timeout=5).read())
        assert [e["n"] for e in result["events"]] == [0, 1]
        assert result["score"]["success"]
    finally:
        server.stop()


def test_page_clock_conversion():
    offset = clock.sample_offset(lambda: 0.0, samples=3)
    assert clock.to_monotonic_ns(1.5, offset, offset) == offset + 1_500_000
    try:
        clock.to_monotonic_ns(1.5, offset, offset + 3_000_000)
    except ValueError:
        pass
    else:
        raise AssertionError("drifted run accepted")


def test_the_goal_is_met_by_the_event_that_completes_it():
    def scroll(t, way):
        return {"type": "scroll", "dir": way, "t_ms": t}

    assert tasks.score("scroll-down", 0, [scroll(1, "down"), scroll(2, "down")])["met_t_ms"] == 1
    events = [scroll(1, "down"), scroll(2, "up"), scroll(3, "up")]
    assert tasks.score("replaced", 0, events)["met_t_ms"] == 2
    gone = {"type": "mutated", "t_ms": 5}
    assert tasks.score("vanished", 0, [gone])["met_t_ms"] == 5
