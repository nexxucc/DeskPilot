import asyncio

from bench.desktop import stage
from bench.desktop.execute import DesktopRun
from bench.desktop.tasks import TASKS
from bench.runner import RunSpec
from deskpilot.trace import Tracer
from tests.test_desktop import FakeHypr


def fake_system(shown, steps):
    """A system that, after the first instruction, asks once, acts, and the app shows `steps` in turn."""

    def start(system, intents, emit, run):
        async def go():
            version = 0
            while not (intents.get() and intents.get().state == "FINAL"):
                version = await intents.changed(version)
            emit("call_start", gen=1, rev=1, goal=1, mode="text")
            await asyncio.sleep(0.05)
            emit("call_end", gen=1, finish="ok", usage={"total_tokens": 9})
            for state in steps:
                emit("action", gen=1, rev=1, goal=1, verb="click")
                shown.append(state)
                await asyncio.sleep(0.05)
            await asyncio.sleep(10)

        return asyncio.create_task(go())

    return start


async def one(tmp_path, task_id, steps, monkeypatch):
    hypr = FakeHypr()
    desktop = stage.Desktop(hypr, tmp_path)
    shown, killed = [], []

    def kill(pid):
        killed.append(pid)
        hypr.windows[:] = [w for w in hypr.windows if w.pid != pid]

    monkeypatch.setattr(stage, "_kill", kill)
    desktop.read = lambda run: shown[-1] if shown else TASKS[task_id].begin
    run = DesktopRun(desktop, fake_system(shown, steps), idle_s=0.4, max_s=10)
    spec = RunSpec("r00001", "B1", task_id, 0, 1)
    with Tracer(tmp_path / "t.jsonl", "r00001") as tracer:
        row = await run(spec, tracer)
    return row, hypr, killed


async def test_a_baseline_run_is_judged_from_the_app_and_timed_from_the_end_of_speech(tmp_path, monkeypatch):
    row, hypr, killed = await one(tmp_path, "calc-times", ["12", "12×9", "108"], monkeypatch)
    assert row["status"] == "ok" and row["outcome"] == "success"
    assert (row["wrong"], row["extra"], row["calls"], row["tokens"]) == (0, 0, 1, 9)
    assert row["latency_ms"] > 0 and killed == [1001]
    assert not any(e[0] in ("move", "cover") for e in hypr.log)


async def test_a_wrong_result_and_the_window_disturbance_on_the_first_call(tmp_path, monkeypatch):
    row, hypr, _ = await one(tmp_path, "calc-covered", ["99", "7+5", "12"], monkeypatch)
    assert row["outcome"] == "success" and row["wrong"] == 1  # 99 is not on the way to 12
    assert sum(e[0] == "cover" for e in hypr.log) == 1  # once, however many calls


async def test_a_run_where_nothing_happens_is_nothing(tmp_path, monkeypatch):
    row, _, _ = await one(tmp_path, "files-open", [], monkeypatch)
    assert row["outcome"] == "nothing" and row["latency_ms"] is None
