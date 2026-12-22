import asyncio
import json

from bench import report, runner
from bench.desktop import matrix
from bench.desktop.tasks import TASKS


def test_plan_fits_the_call_budget_and_interleaves_systems():
    parts = matrix.matrices("live", "abc")
    runs, calls = matrix.estimate(parts)
    assert runs == 48 and calls <= matrix.CALL_LIMIT * (1 - matrix.SPARE)
    specs = runner.plan(parts[0][1])
    assert {s.task for s in specs} == set(TASKS) and len(parts) == 1
    for task in TASKS:  # every task meets every system once, on the same scene seed
        mine = [s for s in specs if s.task == task]
        assert sorted({s.system for s in mine}) == sorted(matrix.LIVE_SYSTEMS) and len(mine) == 6
    assert "OVER" not in matrix.describe(parts)


def test_every_system_has_a_picture_rule():
    for _, m in matrix.matrices("live", "abc"):
        assert set(m.settings["image"]) == set(m.systems)
    assert matrix.IMAGE["ours-always"] == "always" and matrix.IMAGE["ours"] == "when_needed"


def test_run_matrix_takes_rows_from_a_desktop_run(tmp_path):
    m = runner.Matrix("replay", ("B1",), ("calc-times",), 1, 1, "abc", matrix.settings("A", ("B1",)))

    async def execute(spec, tracer):
        tracer.emit("speech_end_truth")
        return {"status": "ok", "outcome": "success", "latency_ms": 900.0, "wrong": 0, "extra": 0, "calls": 1}

    asyncio.run(runner.run_matrix(tmp_path, m, execute))
    row = runner.read_results(tmp_path)[0]
    assert row["outcome"] == "success" and row["task"] == "calc-times"


def test_report_names_the_picture_rule_per_task(tmp_path):
    m = runner.Matrix(
        "replay", ("B0", "B1"), ("calc-times",), 1, 1, "abc", matrix.settings("A", ("B0", "B1"))
    )

    async def execute(spec, tracer):
        tracer.emit("speech_end_truth")
        return {"status": "ok", "outcome": "success", "latency_ms": 900.0, "wrong": 0, "extra": 1, "calls": 1}

    asyncio.run(runner.run_matrix(tmp_path, m, execute))
    text = report.report(report.load([tmp_path]))
    assert "B0 (always)" in text and "B1 (when_needed)" in text and "calc-times" in text
    assert json.loads((tmp_path / "manifest.json").read_text())["settings"]["desktop"] is True


def test_a_command_held_for_the_regret_floor_is_not_a_rate_limit():
    from bench.runner import rate_limited

    held = [{"ev": "guard", "outcome": "waiting", "reason": "regret"}]
    limited = [{"ev": "guard", "outcome": "waiting", "reason": "rate_limit"}]
    assert not rate_limited(held, {})
    assert rate_limited(limited, {})
