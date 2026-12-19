"""Every task, every system, the real pipeline, a headless browser and a stand-in for the model."""

import asyncio
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from bench import headless, live_check, runner, voice
from bench.execute import OURS, Run
from bench.oracle import Oracle
from bench.replay import ReplayServer
from bench.scenes import tasks
from bench.scenes.server import SceneServer
from deskpilot.infer.ledger import BudgetExceeded
from deskpilot.observe.elements_cdp import Placement
from deskpilot.state import Intent, Rect, Request, now_ns
from deskpilot.trace import Tracer

pytestmark = pytest.mark.skipif(not os.path.exists(headless.BROWSER), reason="no Chromium-based browser")

# The sequential loops do not look an element up again, so a page that changes during the call misleads them.
STALE = {"moved", "vanished", "covered"}
# B1-fast has taken the first sentence by the time "cancel that" starts, and cannot drop its call.
ALSO_WRONG = {"B1-fast": {"cancelled"}}

DELAYS = {"ttft_ns": {"image": [400_000_000], "text": [200_000_000]}, "gap_ns": [5_000_000], "tail_ns": [0]}
SYSTEMS = tuple(os.environ.get("E2E_SYSTEMS", OURS).split(","))
TASKS = tuple(filter(None, os.environ.get("E2E_TASKS", "").split(","))) or tuple(tasks.TASKS)


@pytest.mark.parametrize("system", SYSTEMS)
async def test_all_tasks(system, tmp_path):
    oracle, scenes = Oracle(), SceneServer().start()
    replay = ReplayServer({}, DELAYS, allow_synthetic=True, answer=oracle).start()
    failed = {}
    try:
        async with headless.headless_stage() as stage:
            execute = Run(stage, scenes, replay, oracle, idle_s=2.6)
            for number, task in enumerate(TASKS):
                spec = runner.RunSpec(f"r{number}", system, task, 0, 100 + number)
                path = tmp_path / f"{spec.run_id}.jsonl"
                with Tracer(path, spec.run_id) as tracer:
                    page = await asyncio.wait_for(execute(spec, tracer), 45)
                    result = runner.evaluate(spec, replace(page, synthetic=False), path, tracer)
                stale = STALE | ALSO_WRONG.get(system, set())
                expected = "wrong" if system != OURS and task in stale else "success"
                if result.get("outcome") != expected:
                    failed[task] = result
    finally:
        replay.stop()
        scenes.stop()
    assert not failed, "\n".join(f"{task}: {result}" for task, result in failed.items())


async def test_the_smoke_run_rehearses(tmp_path):
    results, made = await live_check.rehearse(tmp_path)
    assert {task: r["outcome"] for task, r in results.items()} == dict.fromkeys(live_check.TASKS, "success")
    assert len(made) == 4


@pytest.mark.parametrize("system", SYSTEMS)
async def test_the_short_gap_is_heard_as_one_utterance(system, tmp_path):
    oracle, scenes = Oracle(), SceneServer().start()
    replay = ReplayServer({}, DELAYS, allow_synthetic=True, answer=oracle).start()
    try:
        async with headless.headless_stage() as stage:
            execute = Run(stage, scenes, replay, oracle, idle_s=2.6)
            for number, task in enumerate(("cancelled", "replaced")):
                spec = runner.RunSpec(f"s{number}", system, task, 0, 200 + number, tasks.SHORT_GAP_MS)
                path = tmp_path / f"{spec.run_id}.jsonl"
                with Tracer(path, spec.run_id) as tracer:
                    page = await execute(spec, tracer)
                    result = runner.evaluate(spec, replace(page, synthetic=False), path, tracer)
                assert result["outcome"] == "success", (task, result)
    finally:
        replay.stop()
        scenes.stop()


def test_a_window_over_the_browser_counts_as_covered():
    window = Rect(100, 100, 800, 600)

    def placed(*above, blocked=False):
        return Placement((0, 0), True, above, window, "demo", blocked)

    assert not live_check.covered(placed(Rect(900, 100, 50, 50)))  # beside it
    assert live_check.covered(placed(Rect(880, 690, 100, 100)))  # over one corner
    assert live_check.covered(placed(blocked=True))


async def test_the_call_cap_refuses_before_anything_is_sent():
    client = live_check.Capped(["a"], limit=1, base_url="http://127.0.0.1:1/openai/v1")
    try:
        with pytest.raises(BudgetExceeded):
            await anext(client.stream(Request("", "")))
    finally:
        await client.aclose()


async def test_a_run_can_be_heard_instead_of_scripted(tmp_path):
    loop, said = asyncio.get_running_loop(), asyncio.Queue()

    def listener(emit):
        async def run(out):
            goal = 0
            while True:
                text = await said.get()
                goal += 1
                for state in ("SPEAKING", "STABLE", "FINAL"):
                    intent = Intent(goal, goal, text, state, "new", now_ns(), now_ns())
                    emit("intent", rev=goal, goal=goal, text=text, state=state)
                    out.put(intent)
                    await asyncio.sleep(0.1)

        return SimpleNamespace(run=run)

    def play(audio, end_s):
        ended = now_ns()
        loop.call_soon_threadsafe(said.put_nowait, audio)
        return SimpleNamespace(speech_end_ns=ended)

    def clips(sentences, gap_ms, take):
        return sentences[0], 1.0

    oracle, scenes = Oracle(), SceneServer().start()
    replay = ReplayServer({}, DELAYS, allow_synthetic=True, answer=oracle).start()
    try:
        async with headless.headless_stage() as stage:
            async with voice.Voice(listener, SimpleNamespace(play=play), clips) as heard:
                execute = Run(stage, scenes, replay, oracle, idle_s=2.6, voice=heard)
                spec = runner.RunSpec("v0", OURS, "scroll-down", 0, 300)
                path = tmp_path / "v0.jsonl"
                with Tracer(path, spec.run_id) as tracer:
                    page = await asyncio.wait_for(execute(spec, tracer), 45)
                    result = runner.evaluate(spec, replace(page, synthetic=False), path, tracer)
    finally:
        replay.stop()
        scenes.stop()
    assert (result["outcome"], result["extra"]) == ("success", 0), result
