"""Accuracy on your own recordings (data/user-voice): recognisers, stop words and what the
listener would do. No timing: the clips are decoded in parallel.

``python bench/speech/userscore.py`` prints counts and clip ids only (``--kind`` scores one kind).
Transcripts go to data/tmp.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import offline
import stopwords
import stt

from deskpilot.listen.apps import fix_app_name
from deskpilot.listen.audio import BLOCK, RATE
from deskpilot.listen.intent import IntentTracker
from deskpilot.listen.speech import Listener
from deskpilot.listen.stop import is_stop
from deskpilot.listen.stt import Parakeet, PauseDetector
from deskpilot.listen.text import word_errors

CLIPS = Path(__file__).parents[2] / "data/user-voice"
PAUSES = (150, 200)
_worker: dict = {}


def _start() -> None:
    _worker.update(parakeet=Parakeet(threads=2), kroko=stt.recogniser("zipformer-kroko", 1))


def published(audio: np.ndarray, pause_ms: int) -> list[str]:
    """The relation of every new goal, or extension of one, the listener publishes for this audio."""
    audio = np.concatenate([audio, np.zeros(2 * RATE, np.float32)])
    out, rev, goal = [], 0, 0
    with ThreadPoolExecutor(1) as pool:
        tracker = IntentTracker(pause_ms=pause_ms)
        listener = Listener(PauseDetector(pause_ms=pause_ms), _worker["parakeet"], pool, tracker)
        for i in range(0, audio.size - BLOCK + 1, BLOCK):
            for intent in listener.feed(audio[i : i + BLOCK], i * 10**9 // RATE):
                if intent.rev != rev:
                    rev = intent.rev
                    if intent.goal != goal or intent.relation == "extends":
                        out.append(intent.relation)
                    goal = intent.goal
            for _, job, _ in list(listener._jobs):
                job.result()  # the recording plays faster than real time
    return out


def _one(row: dict, listener_only: bool = False) -> dict:
    path = CLIPS / f"{row['id']}.wav"
    audio, bounds = stt.load(path), (row["start_s"], row["end_s"])
    out = {"id": row["id"], "kind": row["kind"], "reference": row["text"]}
    if listener_only:
        return out | {f"listener{p}": published(audio, p) for p in PAUSES}
    decoded = offline.run_clip(_worker["parakeet"]._recognizer, row["id"], audio, row["text"], bounds, False)
    for r in decoded:
        if r["pause_ms"] in PAUSES:
            out[f"parakeet{r['pause_ms']}"] = {k: r[k] for k in ("text", "exact", "usable", "mid_sentence")}
    kroko = stt.run_clip(_worker["kroko"], row["id"], audio, row["text"], bounds, False)
    fixed = fix_app_name(kroko["text"], list(offline.app_names()))
    usable = word_errors(row["text"], fixed)[0] == 0
    out["kroko"] = {"text": kroko["text"], "exact": kroko["exact"], "usable": usable}
    for name, rec, streaming in (
        ("kroko", _worker["kroko"], True),
        ("rolling", _worker["parakeet"]._recognizer, False),
    ):
        stopwords._worker.update(rec=rec, streaming=streaming, rolling=not streaming)
        seen = stopwords._one(("user", row["id"], path))["seen"]
        out[f"{name}_stop"] = any(map(is_stop, seen))
    for pause in PAUSES:
        out[f"listener{pause}"] = published(audio, pause)
    return out


def verdict(r: dict, actions: list[str]) -> str:
    """ "ok", "missed" (a stop or correction not acted on locally) or "wrong"."""
    if r["kind"] == "stop" or r["reference"] == "Cancel that request now.":
        if actions == ["cancels"]:
            return "ok"
        return "wrong" if set(actions) - {"cancels"} else "missed"
    if r["kind"] == "backchannel":
        return "wrong" if actions else "ok"
    if r["kind"] == "correction":
        wanted = "replaces" if "scroll up" in r["reference"].lower() else "cancels"
        return "ok" if wanted in actions else "missed"
    if {"cancels", "replaces"} & set(actions):
        return "wrong"
    return "ok" if actions else "missed"


def main() -> None:
    kinds = ("benchmark", "correction", "stop", "backchannel", "chatter")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=kinds)
    parser.add_argument("--listener", action="store_true", help="only what the listener publishes")
    args = parser.parse_args()
    rows = [json.loads(line) for line in (CLIPS / "clips.jsonl").read_text(encoding="utf-8").splitlines()]
    if args.kind:
        rows = [r for r in rows if r["kind"] == args.kind]
        kinds = (args.kind,)
    with ProcessPoolExecutor(4, initializer=_start) as pool:
        results = list(pool.map(partial(_one, listener_only=args.listener), rows))
    stt.OUT.mkdir(parents=True, exist_ok=True)
    name = "user.listener" if args.listener else "user.score"
    (stt.OUT / f"{name}{'.' + args.kind if args.kind else ''}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in results), encoding="utf-8"
    )
    for name in () if args.listener else ("parakeet150", "parakeet200", "kroko"):
        for kind in kinds:
            part = [r for r in results if r["kind"] == kind]
            line = f"{name} {kind}: exact {sum(r[name]['exact'] for r in part)}/{len(part)}"
            line += f" usable {sum(r[name]['usable'] for r in part)}"
            if name != "kroko":
                line += f" paused_mid_sentence {sum(r[name]['mid_sentence'] for r in part)}"
            print(line)
    for name in () if args.listener else ("kroko_stop", "rolling_stop"):
        fired = {k: f"{sum(r[name] for r in results if r['kind'] == k)}" for k in kinds}
        cancel = sum(r[name] for r in results if r["reference"] == "Cancel that request now.")
        print(f"{name} clips where a partial matched: {fired}; of benchmark, 'cancel' takes {cancel}")
    for pause in PAUSES:
        for kind in kinds:
            part = [
                (r["id"], verdict(r, r[f"listener{pause}"]), r[f"listener{pause}"])
                for r in results
                if r["kind"] == kind
            ]
            count = {v: sum(x[1] == v for x in part) for v in ("ok", "missed", "wrong")}
            print(f"listener {pause} ms {kind}: {count}")
            for key, v, actions in part:
                if v != "ok":
                    print(f"    {v} {key} {actions}")


if __name__ == "__main__":
    main()
