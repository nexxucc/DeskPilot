"""The whole agent hearing recordings: does talk that is not for it do anything, and how fast does
"stop" end a running task?

The real agent, listener and virtual microphone on a headless page. The model is a stand-in that
scrolls on and on for one sentence and answers ``none`` to everything else, so these numbers judge
the listening, holding and cancelling, never a model.

``--mode idle|busy|barge --part i/n`` plays clips and saves what happened; ``--report`` sums it up.
Only ids, counts and times are printed or saved: no transcript.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from bench import player, voice
from bench.live_check import REHEARSAL_DELAYS
from bench.replay import ReplayServer
from bench.scenes.server import SceneServer
from deskpilot.execute.input import Opener
from deskpilot.infer.client import ModelClient, data_dir
from deskpilot.infer.scheduler import Config
from deskpilot.main import run_agent
from deskpilot.state import Slot, normalise, now_ns

GOAL = "Open my latest blog post."  # spoken to start a task that keeps going
SCENE = "scroll-down"  # a long article, so there is always something to scroll
PUBLIC_CHATTER = 30
STEPS_BEFORE = 3  # actions seen before the clip is played
OUT = data_dir() / "tmp" / "stt"
MS = 1_000_000


class StandIn:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, key: tuple[str, int, str], context: str) -> str:
        if key[2].removeprefix("instruction ") != normalise(GOAL):
            return "none"
        self.calls += 1
        return "scroll down" if self.calls % 8 < 4 else "scroll up"


def clips(mode: str) -> list[dict]:
    text = (data_dir() / "user-voice/clips.jsonl").read_text(encoding="utf-8")
    user = [json.loads(line) for line in text.splitlines()]
    for row in user:
        row |= {"path": data_dir() / f"user-voice/{row['id']}.wav", "set": "user"}
    if mode == "barge":
        return [r for r in user if r["kind"] == "stop"]
    out = [r for r in user if r["kind"] in ("chatter", "backchannel")]
    lines = (Path(__file__).parent / "chatter.jsonl").read_text(encoding="utf-8").splitlines()
    for row in map(json.loads, lines[:PUBLIC_CHATTER]):
        path = data_dir() / f"speech-clips/voice-commands/{row['id']}.wav"
        out.append(row | {"path": path, "set": "public", "kind": "chatter"})
    return out


class Session:
    """One agent that stays running; every trace event is kept, without its text."""

    def __init__(self, ears, mic) -> None:
        self.ears, self.mic = ears, mic
        self.events: list[dict] = []

    def emit(self, ev: str, t_ns: int | None = None, **extra) -> None:
        extra.pop("text", None)
        self.events.append(extra | {"ev": ev, "t_ns": t_ns or now_ns()})

    def after(self, mark: int, ev: str) -> list[dict]:
        return [e for e in self.events[mark:] if e["ev"] == ev]

    async def play(self, path, start_s_end_s: tuple[float, float]) -> player.Played:
        audio = player.load_clip(path)
        for _ in range(3):
            try:
                return await asyncio.to_thread(self.mic.play, audio, start_s_end_s[1])
            except RuntimeError:  # the clip did not come through whole
                await asyncio.sleep(0.5)
        raise RuntimeError("the virtual microphone failed three times")

    async def until(self, t_ns: int) -> None:
        while now_ns() < t_ns:
            self.ears.check()
            await asyncio.sleep(0.05)

    async def start_goal(self) -> int | None:
        """Speak the task and wait until it is acting. Returns its goal number."""
        audio, end_s = player.benchmark_utterance((GOAL,), 0, 0)
        for _ in range(3):
            mark = len(self.events)
            # a task still running from the clip before is not the one asked for now
            before = max((e.get("goal", 0) for e in self.events), default=0)
            try:
                await asyncio.to_thread(self.mic.play, audio, end_s)
            except RuntimeError:  # the sentence did not come through whole
                await asyncio.sleep(0.5)
                continue
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                acted = self.after(mark, "action")
                acted = [e for e in acted if e["goal"] > before]
                if len(acted) >= STEPS_BEFORE and acted[-1]["goal"] == acted[-STEPS_BEFORE]["goal"]:
                    return acted[-1]["goal"]
                await asyncio.sleep(0.05)
        return None

    async def one(self, mode: str, clip: dict) -> dict:
        row = {"id": clip["id"], "set": clip["set"], "kind": clip["kind"]}
        goal = None
        if mode != "idle":
            goal = await self.start_goal()
            if goal is None:
                return row | {"no_goal": True}
        mark = len(self.events)
        onset = now_ns()
        played = await self.play(clip["path"], (clip["start_s"], clip["end_s"]))
        end = played.speech_end_ns
        await self.until(end + (3000 if mode == "idle" else 5000) * MS)
        actions = self.after(mark, "action")
        intents = self.after(mark, "intent")
        others = [e for e in self.after(mark, "call_start") if goal is None or e["goal"] != goal]
        cancels = [e for e in intents if e.get("relation") == "cancels"]
        row |= {
            "calls": len(others),
            "cancelled": bool(cancels),
            "goal_failed": len(self.after(mark, "goal_failed")),
        }
        if mode == "idle":
            return row | {"actions": len(actions)}
        mine = [e["t_ns"] for e in self.events if e["ev"] == "action" and e["goal"] == goal]
        row |= {
            "actions_for_clip": sum(e["goal"] != goal for e in actions),
            "new_goal": any(e["goal"] > goal for e in intents),
            "kept_going": any(t > end + 1500 * MS for t in mine),
            "last_input_ms": (mine[-1] - end) / MS,
            "word_ms": int(1000 * (clip["end_s"] - clip["start_s"])),
            "running_before": any(onset - 2000 * MS < t <= onset + 1000 * MS for t in mine),
        }
        if cancels:
            row["cancel_ms"] = (cancels[0]["t_ns"] - end) / MS
        return row


async def play(mode: str, part: str) -> None:
    from bench import headless

    index, parts = map(int, part.split("/"))
    chosen = clips(mode)[index - 1 :: parts]
    scenes = SceneServer().start()
    replay = ReplayServer({}, REHEARSAL_DELAYS, allow_synthetic=True, answer=StandIn()).start()
    rows = []
    try:
        async with headless.headless_stage() as stage, voice.recorded() as ears:
            session = Session(ears, ears.mic)
            screen = stage.screen
            await stage.open(scenes.task_url(SCENE, "agenttest", 1))
            deadline = time.monotonic() + 10
            while not any(e["type"] == "ready" for e in scenes.events("agenttest")):
                if time.monotonic() > deadline:
                    raise RuntimeError("the page never became ready")
                await asyncio.sleep(0.05)
            intents, snapshots = Slot(), Slot()
            model = ModelClient(base_url=replay.base_url)
            await model.connect()
            config = replace(Config(), max_calls_per_goal=1000, max_goal_s=120, text_when_limited=False)
            agent = asyncio.create_task(
                run_agent(
                    screen,
                    intents,
                    snapshots,
                    model,
                    Opener(screen.elements.goto),
                    session.emit,
                    scene=SCENE,
                    config=config,
                )
            )
            try:
                async with ears.run(intents, session.emit):
                    await asyncio.sleep(1.0)
                    for clip in chosen:
                        if agent.done():
                            agent.result()
                        rows.append(await session.one(mode, clip))
            finally:
                agent.cancel()
                await asyncio.gather(agent, return_exceptions=True)
                await model.aclose()
    finally:
        replay.stop()
        scenes.stop()
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"agenttest.{mode}.{index}of{parts}.json"
        path.write_text(json.dumps(rows), encoding="utf-8")
    print(f"{mode} part {part}: {len(rows)} clips, no goal {sum('no_goal' in r for r in rows)}")


def report() -> None:
    for mode in ("idle", "busy", "barge"):
        rows = []
        for path in sorted(OUT.glob(f"agenttest.{mode}.*of*.json")):
            rows += json.loads(path.read_text(encoding="utf-8"))
        if not rows:
            continue
        got = [r for r in rows if "no_goal" not in r]
        print(f"{mode}: {len(got)} of {len(rows)} clips")
        for name, kind in sorted({(r["set"], r["kind"]) for r in got}):
            part = [r for r in got if (r["set"], r["kind"]) == (name, kind)]
            line = f"  {name} {kind} n {len(part)}:"
            keys = ("actions", "actions_for_clip", "calls", "cancelled", "new_goal", "kept_going")
            for key in (*keys, "goal_failed", "running_before"):
                if key in part[0]:
                    line += f" {key} {sum(r[key] for r in part)}"
            print(line)
        if mode != "barge":
            continue
        last = np.array([r["last_input_ms"] for r in got])
        after = np.maximum(last, 0)
        print(
            f"  last input after end of word, ms: p50 {np.percentile(last, 50):.0f}"
            f" p95 {np.percentile(last, 95):.0f} max {last.max():.0f}; time to no further input"
            f" p50 {np.percentile(after, 50):.0f} p95 {np.percentile(after, 95):.0f}"
        )
        heard = [r["cancel_ms"] for r in got if "cancel_ms" in r]
        if heard:
            print(
                f"  cancels published n {len(heard)}, ms after end of word: p50"
                f" {np.percentile(heard, 50):.0f} p95 {np.percentile(heard, 95):.0f}"
            )
        for r in got:
            print(
                f"    {r['id']}: last input {r['last_input_ms']:.0f} ms, word {r['word_ms']} ms,"
                f" cancel {r['cancelled']}, kept going {r['kept_going']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("idle", "busy", "barge"), default="idle")
    parser.add_argument("--part", default="1/1")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    report() if args.report else asyncio.run(play(args.mode, args.part))


if __name__ == "__main__":
    main()
