"""Score the sentences the benchmark tasks speak, on every take of each, clean and noisy.

Run: ``python bench/speech/tasksentences.py``. Each sentence is decoded CLEAN_RUNS times clean (the
text is the same each time, the delay is not) and once with each of NOISE_MIXES room recordings.
``--user`` takes your own recordings (data/user-voice) instead, USER_RUNS times each, clean or with
``--noisy`` a room recording mixed in; transcripts are then kept in data/tmp and not printed.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from offline import recogniser, run_clip
from stt import DATA, HERE, OUT, load

SENTENCES = (
    "Click the first result.",
    "Dismiss this.",
    "Scroll down.",
    "Scroll up.",
    "Click the link.",
    "Search for flights to London.",
    "Open my latest blog post.",
    "Turn on reduced motion.",
    "Cancel that request now.",
)
DESKTOP_SENTENCES = (  # version 2: tasks on native apps
    "Calculate twelve times nine.",
    "Calculate seven plus five.",
    "Open the Reports folder.",
    "Open the Photos folder.",
    "Put forty two in the first cell.",
    "Type hello world.",
    "Open the calculator.",
    "Go back to the browser.",
)
CLEAN_RUNS, NOISE_MIXES, USER_RUNS = 5, 10, 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", action="store_true")
    parser.add_argument("--noisy", action="store_true")
    args = parser.parse_args()
    takes = []
    if args.user:
        listed = [DATA / "user-voice/clips.jsonl"]
        folder = DATA / "user-voice"
        counts = ((args.noisy, USER_RUNS),)
    else:
        listed = [HERE / "commands.jsonl", HERE / "stops.jsonl"]
        folder = DATA / "speech-clips/voice-commands"
        counts = ((False, CLEAN_RUNS), (True, NOISE_MIXES))
    for path in listed:
        with path.open(encoding="utf-8") as f:
            takes += [r for r in map(json.loads, f) if r["text"] in SENTENCES]
    assert {t["text"] for t in takes} == set(SENTENCES)
    rec = recogniser("parakeet-v2", 4)
    rows = []
    for take in takes:
        audio = load(folder / f"{take['id']}.wav")
        bounds = (take["start_s"], take["end_s"])
        if take is takes[0]:
            run_clip(rec, take["id"], audio, take["text"], bounds, False)  # warm-up
        for noise, count in counts:
            for k in range(count):
                key = take["id"] if k == 0 else f"{take['id']}#{k}"
                for row in run_clip(rec, key, audio, take["text"], bounds, noise):
                    rows.append({**row, "take": take["id"], "noise": noise})
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f".user-{'noisy' if args.noisy else 'clean'}" if args.user else ""
    with (OUT / f"parakeet-v2.tasks{tag}.pause.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    for pause in (150, 200, 300):
        for noise in sorted({r["noise"] for r in rows}):
            part = [r for r in rows if r["pause_ms"] == pause and r["noise"] == noise]
            delays = [r["delay_s"] for r in part if r["delay_s"] is not None]
            p50, p95 = (int(1000 * v) for v in np.percentile(delays, [50, 95]))
            print(
                f"pause {pause} {'noisy' if noise else 'clean'} n {len(part)}"
                f" exact {sum(r['exact'] for r in part)} usable {sum(r['usable'] for r in part)}"
                f" mid {sum(r['mid_sentence'] for r in part)} missed {sum(r['missed'] for r in part)}"
                f" delay {p50}/{p95}"
            )
    for sentence in SENTENCES:
        for noise in sorted({r["noise"] for r in rows}):
            part = [
                r for r in rows if r["reference"] == sentence and r["pause_ms"] == 200 and r["noise"] == noise
            ]
            wrong = [] if args.user else sorted({r["text"] for r in part if not r["exact"]})
            delays = [r["delay_s"] for r in part if r["delay_s"] is not None]  # a missed clip has none
            p50 = int(1000 * np.median(delays)) if delays else "-"
            print(
                f"{sentence} {'noisy' if noise else 'clean'} exact "
                f"{sum(r['exact'] for r in part)}/{len(part)}"
                f" delay p50 {p50} wrong {wrong}"
            )


if __name__ == "__main__":
    main()
