import asyncio

from bench import demo, headless, live_check
from bench.oracle import Oracle
from bench.replay import ReplayServer
from bench.scenes.server import SceneServer
from deskpilot.infer.client import IMAGE_CHARGE
from deskpilot.infer.ledger import Ledger
from deskpilot.main import TypedSpeech
from deskpilot.state import Intent


def intent(text, goal, state="FINAL", relation="new", end_ns=1_000_000_000):
    return Intent(goal, goal, text, state, relation, end_ns, end_ns)


def test_a_step_ends_after_quiet_and_not_during_a_call(capsys):
    now = [0.0]
    watch = demo.Watch(clock=lambda: now[0])
    watch.event("call_start")
    watch.intent(intent("Scroll down.", 1))
    watch.event("action", 1_700_000_000, verb="scroll", goal=1)
    now[0] = demo.QUIET_S + 1
    assert not watch.finished()
    watch.event("call_end")
    now[0] += demo.QUIET_S
    assert watch.finished()
    out = capsys.readouterr().out
    assert "HEARD: Scroll down." in out and "about 700 ms after you stopped" in out


def test_every_big_line_of_a_practice_run_says_so(capsys, monkeypatch):
    monkeypatch.setattr(demo, "_label", "")
    demo.announce(True)
    demo.big("DONE: scroll")
    lines = [line for line in capsys.readouterr().out.splitlines() if line]
    assert len(lines) == 2 and all("PRACTICE" in line for line in lines)
    assert "stand-in model, the times mean nothing" in lines[0]
    demo.announce(False)
    out = capsys.readouterr().out
    assert f"live model: {demo.MODEL} on Groq" in out and "PRACTICE" not in out


def test_the_stand_in_follows_the_end_of_a_corrected_sentence():
    answer = demo.stand_in(Oracle())
    assert answer(("replaced", 0, "instruction scroll down no scroll up"), "") == "scroll up\ndone"


async def test_a_step_waits_until_the_minute_has_room_for_two_picture_calls(tmp_path, capsys):
    now = [1000.0]
    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: now[0])
    assert demo.minute_wait_s(ledger) == 0
    for _ in range(2):
        ledger.reserve("loop", IMAGE_CHARGE)
    before = ledger.path.read_text()

    async def sleep(seconds):
        now[0] += seconds

    await demo.wait_for_room(ledger, sleep)
    assert 20 < now[0] - 1000 < 30  # 5520 wanted, 2480 left, 8000 a minute comes back
    assert "waiting for the free plan limit: 23 s" in capsys.readouterr().out
    assert ledger.path.read_text() == before  # asking costs nothing


def test_a_wait_for_the_limit_is_shown_and_keeps_the_step_open(capsys):
    now = [0.0]
    watch = demo.Watch(clock=lambda: now[0])
    watch.intent(intent("Scroll down.", 1))
    watch.event("guard", outcome="waiting", reason="rate_limit", wait_s=19.4)
    now[0] = demo.QUIET_S + 1
    assert not watch.finished()
    now[0] = 19.4 + demo.QUIET_S
    assert watch.finished()
    assert "waiting for the free plan limit: 20 s" in capsys.readouterr().out


async def test_one_step_can_be_run_alone(tmp_path, capsys, monkeypatch):
    shown = []

    async def run_step(step, number, *args):
        shown.append((number + 1, step.task))

    class Model:
        async def connect(self):
            pass

        async def aclose(self):
            pass

    waited = []

    async def room():
        waited.append(len(shown))

    monkeypatch.setattr(demo, "run_step", run_step)
    monkeypatch.setattr(demo, "BETWEEN_S", 0.0)
    await demo.demo(
        None, None, lambda emit: TypedSpeech(), Model, tmp_path / "t.jsonl", load_s=0, room=room, only=4
    )
    assert shown == [(4, "replaced")] and waited == [0]


async def test_every_step_runs_in_a_headless_browser(tmp_path, capsys, monkeypatch):
    lines: asyncio.Queue[str] = asyncio.Queue()
    said = iter(
        [
            "Scroll down.",
            "Click the first result.",
            "Search for flights to London.",
            "Scroll down, no, scroll up.",
            "Turn on reduced motion.",
        ]
    )
    show = demo.big

    def big(text):
        show(text)
        if text.startswith("STEP"):
            lines.put_nowait(next(said))

    class Speech(TypedSpeech):
        def __init__(self, emit):
            super().__init__()
            self.lines = lines

    monkeypatch.setattr(demo, "big", big)
    monkeypatch.setattr(demo, "QUIET_S", 1.0)
    monkeypatch.setattr(demo, "BETWEEN_S", 0.0)
    oracle, scenes, made = Oracle(), SceneServer().start(), []
    replay = ReplayServer(
        {}, live_check.REHEARSAL_DELAYS, allow_synthetic=True, answer=demo.stand_in(oracle)
    ).start()
    try:
        async with headless.headless_stage() as stage:
            await demo.demo(
                stage,
                scenes,
                Speech,
                lambda: live_check.Capped(made, limit=demo.MAX_CALLS, base_url=replay.base_url),
                tmp_path / "demo.jsonl",
                load_s=0,
            )
        scores = {run: scenes.result(run)["score"] for run in scenes.runs}
    finally:
        replay.stop()
        scenes.stop()
    out = capsys.readouterr().out
    assert [s["success"] for s in scores.values()] == [True] * 5, (scores, out)
    assert scores["demo1"]["mutated"] and out.count("DONE:") >= 5
    assert len(made) <= demo.MAX_CALLS
