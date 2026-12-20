from bench import ablation, execute
from bench.replay import synthetic_recording


def row(system, task, repeat, ms, outcome="success"):
    return {
        "system": system,
        "task": task,
        "repeat": repeat,
        "latency_ms": ms,
        "status": "ok",
        "outcome": outcome,
    }


def test_variant_switches_early_start_off_and_back():
    before = dict(execute.MEASURING)
    with ablation.variant(ablation.NO_EARLY) as system:
        assert system == execute.OURS
        assert not execute.agent_config(True).early_start
    assert execute.MEASURING == before
    with ablation.variant(execute.OURS):
        assert execute.agent_config(True).early_start


def test_savings_pair_the_same_take_and_skip_failures():
    rows = [
        row("B1", "moved", 0, 900),
        row("B1", "moved", 1, 800),
        row(ablation.NO_EARLY, "moved", 0, 600),
        row(ablation.NO_EARLY, "moved", 1, 500, outcome="failed"),
    ]
    assert ablation.paired(rows, "B1", ablation.NO_EARLY) == [("moved", 300)]


def test_only_tasks_with_a_first_answer_are_run():
    recordings = {("moved", 0, "x"): [], ("dismiss", 1, "x"): [], ("elsewhere", 0, "x"): []}
    assert ablation.recorded_tasks(recordings) == ("moved",)


def listed(*elements: str) -> str:
    return "\n".join(f"{element} 1,1,5,5" for element in elements)


THEN = listed('e15 searchbox "Search flights"', 'e16 link "Old title"', 'e17 button "Search"')
NOW = listed(
    'e1 link "New title"', 'e2 link "Old title"', 'e3 searchbox "Search flights"', 'e4 button "Search"'
)


def test_an_id_follows_the_name_when_it_was_said_and_the_place_otherwise():
    answer = 'type e15 "gate e16"\nclick e17\ndone'
    assert ablation.move_ids(answer, THEN, NOW, "instruction search") == 'type e3 "gate e16"\nclick e4\ndone'
    assert ablation.move_ids("click e16", THEN, NOW, "instruction click the first result") == "click e1"


def test_an_element_that_is_not_on_this_page_is_refused():
    assert ablation.move_ids("click e16", THEN, listed('e9 button "Send"'), "instruction go") == "click e0"


def test_moving_ids_keeps_the_number_of_events():
    rec = synthetic_recording("click e16\ndone")
    new = ablation.moved(rec, THEN, NOW, "instruction click the first result")
    assert len(new.events) == len(rec.events)
    assert "".join(ablation.text_of(data) for _, data in new.events) == "click e1\ndone"
