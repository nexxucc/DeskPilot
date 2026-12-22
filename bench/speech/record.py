"""Record your own commands: read the sentence on screen, the recording stops by itself.

Run in a terminal: ``uv run python bench/speech/record.py``

The clips stay on this machine, in data/user-voice/ (never in git), and nothing is sent anywhere.
Quitting and starting again resumes where it stopped. ``clips.jsonl`` has the format of
``commands.jsonl``, with ``speaker`` added and, for corrections, ``first_end_s``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
from tasksentences import DESKTOP_SENTENCES, SENTENCES

from deskpilot.listen.audio import BLOCK, RATE, blocks
from deskpilot.listen.bounds import speech_bounds
from deskpilot.listen.stt import MODELS, PauseDetector

OUT = Path(__file__).parents[2] / "data/user-voice"
SETTLE_S, SILENCE_MS, LIMIT_S, NOISE_S = 0.7, 1000, 8.0, 3.0
QUIET_DB, CLIP_LEVEL = -40.0, 0.999
GROUPS = (  # kind, takes, sentences
    ("benchmark", 5, SENTENCES),
    ("desktop", 3, DESKTOP_SENTENCES),
    (
        "correction",
        3,
        (
            "Click the first result. No, cancel that.",
            "Scroll down. No, scroll up.",
            "Open my latest blog post. Wait, stop.",
        ),
    ),
    ("stop", 3, ("Stop.", "Wait.", "Never mind.", "Hold on.")),
    ("backchannel", 2, ("Hmm.", "Okay.", "Haan.")),
    (
        "chatter",
        1,
        (
            "I think the weather is getting colder this week.",
            "Did you have anything to eat yet?",
            "My brother is coming over on Sunday.",
            "That film was much longer than I expected.",
            "We should buy some more tea on the way home.",
            "I will call you back in the evening.",
        ),
    ),
)


def plan(seed: int = 1, only: str | None = None) -> list[tuple[str, str, str]]:
    """``(id, kind, sentence)`` in blocks, one take of each sentence per block, shuffled."""
    rng = random.Random(seed)
    out: list[tuple[str, str, str]] = []
    for take in range(max(takes for _, takes, _ in GROUPS)):  # blocks keep takes of one sentence apart
        block = [
            (f"{re.sub(r'[^a-z]+', '-', text.lower()).strip('-')}-{take + 1}", kind, text)
            for kind, takes, sentences in GROUPS
            if take < takes and only in (None, kind)
            for text in sentences
        ]
        rng.shuffle(block)
        while out and block and block[0][2] == out[-1][2]:
            rng.shuffle(block)
        out += block
    return out


def decibels(audio: np.ndarray) -> float:
    return float(20 * np.log10(max(np.sqrt(np.mean(audio**2)), 1e-6)))


def take(stream: Iterator[np.ndarray], seconds: float) -> np.ndarray:
    return np.concatenate(list(itertools.islice(stream, round(seconds * RATE / BLOCK))))


def capture(source: str | None) -> tuple[np.ndarray, bool]:
    """One utterance: ``(audio, whether the detector heard speech)``."""
    stream = blocks(source)
    try:
        take(stream, SETTLE_S)  # the key click is not part of the clip
        print("\n   >>> SPEAK NOW", flush=True)
        detect, got, spoke = PauseDetector(pause_ms=SILENCE_MS), [], False
        for block in itertools.islice(stream, round(LIMIT_S * RATE / BLOCK)):
            got.append(block)
            speaking = detect(block)
            if spoke and not speaking:
                break
            spoke = spoke or speaking
    finally:
        stream.close()
    return np.concatenate(got), spoke


def first_part_end(audio: np.ndarray) -> float | None:
    """Where the first part of a two-part sentence ends: before the longest pause inside it."""
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(MODELS / "silero_vad.onnx")
    config.silero_vad.min_silence_duration = 0.1
    config.silero_vad.min_speech_duration = 0.1
    config.sample_rate = RATE
    vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)
    for i in range(0, audio.size - BLOCK + 1, BLOCK):
        vad.accept_waveform(audio[i : i + BLOCK])
    vad.flush()
    parts = []
    while not vad.empty():
        parts.append((vad.front.start / RATE, (vad.front.start + len(vad.front.samples)) / RATE))
        vad.pop()
    gaps = [(later[0] - earlier[1], earlier[1]) for earlier, later in itertools.pairwise(parts)]
    return round(max(gaps)[1], 2) if gaps else None


def describe(key: str, kind: str, text: str, audio: np.ndarray, spoke: bool) -> tuple[dict, list[str]]:
    bounds = speech_bounds(audio, RATE) if spoke else None
    start, end = bounds or (0.0, audio.size / RATE)
    row = {
        "id": key,
        "text": text,
        "kind": kind,
        "start_s": round(start, 2),
        "end_s": round(end, 2),
        "duration_s": round(audio.size / RATE, 2),
        "speaker": "user",
    }
    if kind == "correction":
        row["first_end_s"] = first_part_end(audio)
    level = decibels(audio[int(start * RATE) : int(end * RATE)])
    clipped = int(np.sum(np.abs(audio) >= CLIP_LEVEL))
    print(f"   length {row['duration_s']:.1f} s   level {level:.0f} dB   peak {np.abs(audio).max():.2f}")
    warnings = []
    if not spoke:
        warnings.append("NO SPEECH HEARD: redo this one")
    if level < QUIET_DB:
        warnings.append("TOO QUIET: move closer or raise the microphone gain")
    if clipped > 3:
        warnings.append("CLIPPED: too loud, move back or lower the gain")
    if audio.size >= (LIMIT_S - 0.1) * RATE:
        warnings.append("hit the 8 s limit: too much noise, or a long sentence")
    return row, warnings


def big(text: str) -> None:
    print(f"\n\n\033[1;97;44m   {text}   \033[0m\n")


def save(folder: Path, rows: dict[str, dict]) -> None:
    part = folder / "clips.jsonl.part"
    part.write_text("".join(json.dumps(r) + "\n" for r in rows.values()), encoding="utf-8")
    part.replace(folder / "clips.jsonl")


def session(folder: Path, source: str | None, ask=input, only: str | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    listed = folder / "clips.jsonl"
    lines = listed.read_text(encoding="utf-8").splitlines() if listed.exists() else []
    rows = {r["id"]: r for r in map(json.loads, lines)}
    todo = [item for item in plan(only=only) if item[0] not in rows]
    if not todo:
        print(f"All {len(rows)} clips are recorded, in {folder}.")
        return
    print(f"{len(rows)} recorded, {len(todo)} to go. Tip: Ctrl and + makes the text larger.")

    ask(f"\nFirst the room: press Enter, then stay quiet for {NOISE_S:.0f} seconds. ")
    stream = blocks(source)
    try:
        take(stream, SETTLE_S)
        noise = take(stream, NOISE_S)
    finally:
        stream.close()
    sf.write(folder / "noise.wav", noise, RATE, subtype="PCM_16")
    print(f"   room noise {decibels(noise):.0f} dB")

    while True:
        ask("\nLevel check: press Enter and say 'testing, one, two, three'. ")
        audio, spoke = capture(source)
        _, warnings = describe("check", "check", "", audio, spoke)
        print(*(f"   ! {w}" for w in warnings), sep="\n")
        if ask("[Enter] go on, r = check again ").strip().lower() != "r":
            break

    total = len(rows) + len(todo)
    for number, (key, kind, text) in enumerate(todo, len(rows) + 1):
        big(text)
        if ask(f"{number}/{total}  [Enter] record, q = quit ").strip().lower() == "q":
            return
        while True:
            audio, spoke = capture(source)
            row, warnings = describe(key, kind, text, audio, spoke)
            print(*(f"   ! {w}" for w in warnings), sep="\n")
            path = folder / f"{key}.wav"
            sf.write(path, audio, RATE, subtype="PCM_16")
            rows[key] = row
            save(folder, rows)
            answer = ask("[Enter] next, r = redo, p = play back, q = quit ").strip().lower()
            while answer == "p":
                subprocess.run(["pw-play", str(path)], check=False)
                answer = ask("[Enter] next, r = redo, p = play back, q = quit ").strip().lower()
            if answer != "r":
                break
            big(text)
        if answer == "q":
            return
    print(f"\nDone: {len(rows)} clips in {folder}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="PipeWire source; default: the system microphone")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", choices=[kind for kind, _, _ in GROUPS], help="record one group only")
    args = parser.parse_args()
    try:
        session(args.out, args.source, only=args.only)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Recorded clips are kept.")


if __name__ == "__main__":
    main()
