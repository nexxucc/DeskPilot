"""How early could the model call start, if it did not wait for the text of the pause decode?

``--part i/n`` decodes, once, every stretch of audio any rule would decode, and notes text and cost.
``--report`` replays each rule on those against one decoder (no new decoding). A rule is chosen on
your takes 1-2 and the public clips, and reported on your takes 3-5. Transcripts stay in data/tmp.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time

import numpy as np
from offline import WINDOW, detector, recogniser
from stt import DATA, HERE, OUT, load
from tasksentences import SENTENCES
from together import capture_load

from deskpilot.listen.audio import RATE
from deskpilot.listen.rolling import ROLL_LEAD, Rolling
from deskpilot.listen.text import canonical

PUBLIC_PER_SENTENCE, PUBLIC_OTHERS = 5, 40
TAIL_S, PAUSE_MS, SPACING_S, EARLY_CALLS = 1.0, 200, 0.25, 2
# name: (silence before an early decode in ms, only on a sentence end, take agreeing partials)
RULES = {
    "now": (None, False, False),
    "silence64": (64, False, False),
    "silence96": (96, False, False),
    "silence128": (128, False, False),
    "silence64+end": (64, True, False),
    "silence96+end": (96, True, False),
    "partials-agree": (None, False, True),
    "silence96+agree": (96, False, True),
}
SILENCES = (64, 96, 128)
MAX_EXTRA_WASTE = 0.2  # calls per clip above "now" that the chosen rule may waste


def clips() -> list[dict]:
    out = []
    for line in (DATA / "user-voice/clips.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["kind"] in ("benchmark", "correction"):
            take = int(row["id"].rsplit("-", 1)[1])
            group = "select" if take <= 2 else "report"
            out.append(row | {"path": str(DATA / f"user-voice/{row['id']}.wav"), "group": group})
    public = []
    for name in ("commands.jsonl", "stops.jsonl"):
        public += map(json.loads, (HERE / name).read_text(encoding="utf-8").splitlines())
    chosen = [r for s in SENTENCES for r in [r for r in public if r["text"] == s][:PUBLIC_PER_SENTENCE]]
    others = [r for r in public if r["text"] not in SENTENCES]
    chosen += others[:: len(others) // PUBLIC_OTHERS][:PUBLIC_OTHERS]  # spread through the list
    for row in chosen:
        path = str(DATA / f"speech-clips/voice-commands/{row['id']}.wav")
        out.append(row | {"path": path, "group": "public"})
    return out


def events(audio: np.ndarray) -> dict[str, list[tuple[int, int]]]:
    """For each kind of decode, the (from, to) samples in the order they would be asked for."""
    found: dict[str, list] = {"pause": [], "roll": []} | {f"e{ms}": [] for ms in SILENCES}
    detectors = {ms: detector(ms) for ms in (*SILENCES, PAUSE_MS)}
    before = dict.fromkeys(detectors, False)
    roll, start = Rolling(), None
    for i in range(0, audio.size - WINDOW + 1, WINDOW):
        at = i + WINDOW
        for ms, vad in detectors.items():
            vad.accept_waveform(audio[i:at])
            speaking = vad.is_speech_detected()
            if ms == PAUSE_MS:
                if speaking and start is None:
                    start = max(0, at - ROLL_LEAD)
                if span := roll.span(speaking, at):
                    found["roll"].append(span)
            if before[ms] and not speaking and start is not None:
                found["pause" if ms == PAUSE_MS else f"e{ms}"].append((start, at))
            before[ms] = speaking
    return found


def measure(part: str) -> None:
    index, parts = map(int, part.split("/"))
    load_process = mp.get_context("spawn").Process(target=capture_load, daemon=True)
    load_process.start()
    rec = recogniser("parakeet-v2", 4)

    def run(audio):
        wall, cpu = time.perf_counter(), time.process_time()
        stream = rec.create_stream()
        stream.accept_waveform(RATE, audio)
        rec.decode_stream(stream)
        return stream.result.text, time.perf_counter() - wall, time.process_time() - cpu

    run(np.zeros(RATE, np.float32))
    rows = []
    for clip in clips()[index - 1 :: parts]:
        audio = np.concatenate([load(clip["path"]), np.zeros(int(TAIL_S * RATE), np.float32)])
        done: dict = {}
        found = events(audio)
        for spans in found.values():
            for a, b in spans:
                if (a, b) not in done:
                    done[a, b] = run(audio[a:b])
        jobs = {kind: [(b / RATE, *done[a, b]) for a, b in spans] for kind, spans in found.items()}
        row = {k: clip[k] for k in ("id", "group", "end_s")}
        rows.append(row | {"seconds": audio.size / RATE, "jobs": jobs})
    OUT.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (OUT / f"earlystart.{index}of{parts}.jsonl").write_text(text, encoding="utf-8")
    print(f"part {part}: {len(rows)} clips")


def replay(clip: dict, rule: str) -> dict | None:
    """One decoder, jobs in the order asked for. Returns when the useful call starts, and waste."""
    silence, only_end, agree = RULES[rule]
    kinds = ["roll", "pause"] + ([f"e{silence}"] if silence else [])
    asked = sorted((job[0], kind, job) for kind in kinds for job in clip["jobs"][kind])
    free, roll_done, extra_cpu, last_partial, ready = 0.0, 0.0, 0.0, "", []
    for t, kind, (_, text, wall, cpu) in asked:
        if kind == "roll" and roll_done > t:
            continue  # the decoder is still behind
        free = max(t, free) + wall
        words = canonical(text)
        if kind == "roll":
            roll_done = free
            if agree and words and words == last_partial:
                ready.append((free, words))
            last_partial = words
        elif kind == "pause":
            ready.append((free, words))
        else:
            extra_cpu += cpu
            if not only_end or text.rstrip().endswith((".", "?", "!")):
                ready.append((free, words))
    finals = [canonical(job[1]) for job in clip["jobs"]["pause"]]
    if not finals or not finals[-1]:
        return None
    final = finals[-1]
    calls: list[tuple[float, str]] = []
    for at, words in sorted(ready):
        if not words or (calls and words == calls[-1][1]):
            continue
        if len(calls) >= EARLY_CALLS and words != final:
            continue
        calls.append((max(at, calls[-1][0] + SPACING_S) if calls else at, words))
    useful = next((at for at, words in calls if words == final), None)
    if useful is None:  # the final text always gets its call
        useful = max(free, calls[-1][0] + SPACING_S if calls else free)
    return {
        "start": useful - clip["end_s"],
        "first_right": bool(calls) and calls[0][1] == final,
        "wasted": sum(words != final for _, words in calls),
        "extra_cpu": extra_cpu,
        "seconds": clip["seconds"],
    }


def summary(rows: list[dict], rule: str) -> dict:
    got = [r for r in (replay(clip, rule) for clip in rows) if r]
    p50, p95 = (int(1000 * v) for v in np.percentile([r["start"] for r in got], [50, 95]))
    return {
        "n": len(got),
        "p50": p50,
        "p95": p95,
        "first_right": sum(r["first_right"] for r in got),
        "wasted": sum(r["wasted"] for r in got),
        "cores": sum(r["extra_cpu"] for r in got) / sum(r["seconds"] for r in got),
    }


def report() -> None:
    rows = []
    for path in sorted(OUT.glob("earlystart.*of*.jsonl")):
        rows += map(json.loads, path.read_text(encoding="utf-8").splitlines())
    groups = {
        "choose (takes 1-2 + public)": [r for r in rows if r["group"] != "report"],
        "report (takes 3-5)": [r for r in rows if r["group"] == "report"],
    }
    chosen = None
    for name, part in groups.items():
        print(name)
        table = {rule: summary(part, rule) for rule in RULES}
        for rule, s in table.items():
            print(
                f"  {rule:16} n {s['n']} start p50 {s['p50']} p95 {s['p95']} first call right"
                f" {s['first_right']}/{s['n']} wasted calls {s['wasted']} extra cores {s['cores']:.2f}"
            )
        if chosen is None:
            limit = table["now"]["wasted"] + MAX_EXTRA_WASTE * table["now"]["n"]
            chosen = min((r for r in RULES if table[r]["wasted"] <= limit), key=lambda r: table[r]["p50"])
            print(f"  chosen: {chosen}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", default="1/1")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    report() if args.report else measure(args.part)


if __name__ == "__main__":
    main()
