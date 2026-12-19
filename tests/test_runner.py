import json
import time
from dataclasses import replace

import pytest

from bench import report, runner

MATRIX = runner.Matrix("replay", ("B0", "B1"), ("first-result", "cancelled"), 3, seed=4, commit="abc")


def fake_execute(behaviour=lambda spec: "click"):
    async def execute(spec, tracer):
        kind = behaviour(spec)
        if kind == "crash":
            raise RuntimeError("boom")
        if kind == "gone":
            raise runner.Unavailable("browser closed")
        offset = 1_000_000_000
        base = time.monotonic_ns()
        ms = 1_000_000
        ids = {"gen": 1, "rev": 1, "goal": 1}
        tracer.emit("speech_end_truth", t_ns=base)
        tracer.emit("intent", t_ns=base + 100 * ms, state="FINAL")
        tracer.emit("call_start", t_ns=base + 110 * ms, mode="image", **ids)
        tracer.emit("first_token", t_ns=base + 500 * ms, **ids)
        tracer.emit("cmd_emitted", t_ns=base + 540 * ms, **ids)
        tracer.emit("call_end", t_ns=base + 560 * ms, usage={"total_tokens": 100}, **ids)
        tracer.emit("action", t_ns=base + 570 * ms, **ids)
        events = []
        if spec.task == "first-result":
            events = [{"type": "click", "k": "result-1", "t_ms": (base + 600 * ms - offset) / 1e6}]
        drift = 5 * ms if kind == "drift" else 0
        return runner.PageData(events, offset, offset + drift)

    return execute


def test_plan_is_interleaved_paired_and_repeatable():
    specs = runner.plan(MATRIX)
    assert specs == runner.plan(MATRIX) and len(specs) == 12
    for i in range(0, 12, 2):
        a, b = specs[i : i + 2]
        assert {a.system, b.system} == {"B0", "B1"}
        assert (a.task, a.repeat, a.scene_seed) == (b.task, b.repeat, b.scene_seed)
    assert len({s.run_id for s in specs}) == 12


async def test_runs_are_judged_resumed_and_reported(tmp_path):
    def first(spec):
        return {"r00002": "drift", "r00003": "crash", "r00005": "gone"}.get(spec.run_id, "click")

    with pytest.raises(runner.Unavailable):
        await runner.run_matrix(tmp_path, MATRIX, fake_execute(first))
    rows = runner.read_results(tmp_path)
    assert [r["status"] for r in rows] == ["ok", "ok", "discarded", "ok", "ok"]
    assert rows[3]["outcome"] == "error"
    with (tmp_path / "results.jsonl").open("a") as f:
        f.write('{"run_id": "r000')  # cut off by an interruption

    done = []

    def rest(spec):
        done.append(spec.run_id)
        return "click"

    rows = await runner.run_matrix(tmp_path, MATRIX, fake_execute(rest))
    assert done == ["r00002"] + [f"r{i:05d}" for i in range(5, 12)]
    good = next(r for r in rows if r["task"] == "first-result" and r.get("outcome") == "success")
    assert good["latency_ms"] == pytest.approx(600, abs=0.01)
    assert (good["calls"], good["tokens"], good["first_call_mode"]) == (1, 100, "image")

    text = report.report(report.load([tmp_path]))
    assert "Replayed model timing" in text and "Live runs" not in text
    assert "600 [600, 600]" in text
    stages = report.segments(report.read_trace(tmp_path / "traces" / f"{good['run_id']}.jsonl"))
    assert list(stages.values()) == pytest.approx([100, 10, 390, 40, 30, 30], abs=0.01)


async def test_different_settings_or_code_are_not_mixed(tmp_path):
    await runner.run_matrix(tmp_path / "a", MATRIX, fake_execute())
    with pytest.raises(ValueError, match="different settings"):
        await runner.run_matrix(
            tmp_path / "a", runner.Matrix(**{**MATRIX.__dict__, "seed": 9}), fake_execute()
        )
    other = runner.Matrix(**{**MATRIX.__dict__, "commit": "def"})
    await runner.run_matrix(tmp_path / "b", other, fake_execute())
    with pytest.raises(ValueError, match="pooled"):
        report.load([tmp_path / "a", tmp_path / "b"])
    live = runner.Matrix(**{**MATRIX.__dict__, "mode": "live"})
    await runner.run_matrix(tmp_path / "c", live, fake_execute())
    text = report.report(report.load([tmp_path / "a", tmp_path / "c"]))
    assert text.index("## Live runs") < text.index("## Replayed model timing")
    assert json.loads((tmp_path / "c" / "manifest.json").read_text())["mode"] == "live"


def test_acting_on_the_start_of_a_sentence_counts_as_cut_short():
    def trace(text):
        return [
            {"ev": "intent", "rev": 1, "text": text},
            {"ev": "call_start", "rev": 1, "gen": 1},
            {"ev": "action", "gen": 1},
        ]

    sentences = ("Scroll down.",)
    assert runner.cut_short(trace("scroll"), sentences) is True
    assert runner.cut_short(trace("Scroll down"), sentences) is False
    assert runner.cut_short(trace("stroll down"), sentences) is False
    assert runner.cut_short([{"ev": "action", "gen": 1}], sentences) is None


async def test_a_replay_only_system_is_refused_live(tmp_path):
    matrix = runner.Matrix("live", ("B1-fast",), ("scroll-down",), 1, 0, "abc")
    with pytest.raises(ValueError, match="replay"):
        await runner.run_matrix(tmp_path, matrix, None)


async def test_another_sentence_gap_is_only_for_two_sentence_tasks(tmp_path):
    short = runner.Matrix("replay", ("B1",), ("first-result",), 1, 0, "abc", gap_ms=150)
    with pytest.raises(ValueError, match="two sentences"):
        await runner.run_matrix(tmp_path, short, fake_execute())
    assert {s.gap_ms for s in runner.plan(replace(short, tasks=("cancelled",)))} == {150}


def test_actions_after_the_goal_is_met_are_extra():
    trace = [{"ev": "action", "t_ns": t} for t in (100_000_000, 900_000_000)]
    # met by the first action's effect, even if its page time comes out slightly before the action
    assert runner.extra_actions(trace, 99_000_000, by_action=True) == 1
    assert runner.extra_actions(trace, 950_000_000, by_action=True) == 0
    # met by the speech or by the page: every later action is extra
    assert runner.extra_actions(trace, 50_000_000, by_action=False) == 2
    assert runner.extra_actions(trace, None, by_action=True) == 0


async def test_a_rate_limited_run_is_discarded_and_done_again(tmp_path):
    calls = []
    good = fake_execute()

    async def execute(spec, tracer):
        calls.append(spec.run_id)
        if len(calls) == 1:
            raise runner.RateLimited("over 8000 tokens per minute")
        return await good(spec, tracer)

    rows = await runner.run_matrix(tmp_path, MATRIX, execute, limit_wait_s=0)
    first = [r for r in rows if r["run_id"] == calls[0]]
    assert [r["status"] for r in first] == ["discarded", "ok"]
    assert "latency_ms" not in first[0]


def test_only_queueing_after_the_end_of_speech_is_taken_out_of_the_latency():
    ms = 1_000_000
    trace = [
        {"ev": "call_start", "gen": 1, "t_ns": 0},  # made early: 300 of its 400 ms queued during speech
        {"ev": "call_end", "gen": 1, "usage": {"queue_time": 0.4, "prompt_time": 0.1}},
        {"ev": "call_start", "gen": 2, "t_ns": 600 * ms},
        {"ev": "call_end", "gen": 2, "usage": {"queue_time": 0.05}},
        {"ev": "call_start", "gen": 3, "t_ns": 700 * ms},  # cancelled: the server said nothing
    ]
    said = runner.server_times(trace, 300 * ms, 1000 * ms)
    assert said == {"queue_ms": [400.0, 50.0], "prompt_ms": [100.0], "latency_no_queue_ms": 550.0}
    assert runner.server_times(trace, 300 * ms, None)["latency_no_queue_ms"] is None
