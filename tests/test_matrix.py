from types import SimpleNamespace

import pytest

from bench import matrix, report, runner, voice


def test_the_first_day_is_the_single_action_tasks_of_the_three_systems():
    args = matrix.parse(["out", "--day", "1", "--live"])
    assert sorted(args.tasks) == ["dismiss", "first-result", "link", "scroll-down"]
    assert args.systems == ("ours", "B0", "B1") and args.repeats == 5
    other = matrix.parse(["out", "--day", "2", "--live"])
    assert not set(args.tasks) & set(other.tasks) and len(other.tasks) == 8 and other.repeats == 3


def test_scripted_speech_is_refused_for_live_runs():
    with pytest.raises(SystemExit):
        matrix.parse(["out", "--day", "1", "--live", "--scripted"])


def test_a_run_is_not_begun_without_calls_left_for_it():
    ledger = SimpleNamespace(max_calls_day=90, used_today=lambda: 88)
    matrix.check_budget(runner.RunSpec("r", "ours", "link", 0, 1), ledger)
    with pytest.raises(runner.Unavailable, match="budget"):
        matrix.check_budget(runner.RunSpec("r", "ours", "flights", 0, 1), ledger)


def test_finished_runs_are_not_planned_again(tmp_path):
    planned = runner.Matrix("live", ("ours", "B0"), ("link",), 2, 1, "abc")
    first, second = runner.plan(planned)[:2]
    (tmp_path / "results.jsonl").write_text(
        f'{{"run_id": "{first.run_id}", "status": "ok"}}\n'
        f'{{"run_id": "{second.run_id}", "status": "discarded"}}\n'
    )
    assert [s.run_id for s in matrix.remaining(planned, tmp_path)] == [
        s.run_id for s in runner.plan(planned)[1:]
    ]


async def test_a_disturbed_run_is_discarded_repeated_and_counted(tmp_path):
    async def execute(spec, tracer):
        raise runner.Disturbed("the mouse moved")

    planned = runner.Matrix("replay", ("ours",), ("link",), 1, 1, "abc")
    rows = await runner.run_matrix(tmp_path, planned, execute)
    assert [(r["status"], r["reason"]) for r in rows] == [("discarded", "the mouse moved")] * 3
    assert "Discarded attempts" in report.report(report.load([tmp_path]))
    assert matrix.remaining(planned, tmp_path)


def test_a_stand_in_matrix_is_marked_in_the_report():
    row = {"mode": "replay", "status": "synthetic", "system": "ours", "dir": "d", "planned": 1}
    assert "STAND-IN MODEL" in report.report([row | {"stand_in": True}])
    assert "STAND-IN MODEL" not in report.report([row])


async def test_a_listener_that_stopped_is_not_counted_against_a_system():
    heard = voice.Voice(lambda emit: None, mic=None)
    heard._job = SimpleNamespace(done=lambda: True, cancelled=lambda: False, exception=lambda: OSError("x"))
    with pytest.raises(runner.Unavailable):
        heard.check()


async def test_a_clip_that_did_not_come_through_discards_the_run():
    def play(audio, end_s):
        raise RuntimeError("clip not found in the virtual microphone recording")

    heard = voice.Voice(lambda emit: None, SimpleNamespace(play=play), lambda *a: (None, 1.0))
    with pytest.raises(runner.Disturbed):
        await heard.speak(("Click it.",), None, 400, 0)
