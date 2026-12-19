"""Check the speech bounds of the clips in data/user-voice against methods that do not use the
clip's own peak: the room noise sample, the speech detector and the recogniser's token times.

Start: the earlier of the first sound above the room and the detector's start, so that soft onsets
stay in. End: the earlier of the last sound above the room and the detector's end, which runs on
after the voice; an end that is early can only make a measured delay longer. A clip is cut off when
it opens in the middle of speech.

``python bench/speech/userbounds.py`` prints ids and numbers only and changes nothing;
``--write`` puts the corrected bounds in clips.jsonl, keeping the first ones as ``peak_start_s``
and ``peak_end_s``. Transcripts go to data/tmp and are never printed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

from deskpilot.listen.audio import BLOCK, RATE
from deskpilot.listen.stt import MODELS, Parakeet
from deskpilot.state import normalise

DATA = Path(__file__).parents[2] / "data"
CLIPS = DATA / "user-voice"
FOUND = DATA / "tmp/stt/user.bounds.jsonl"
FRAME = RATE // 100


def levels(audio: np.ndarray) -> np.ndarray:
    """dB of each 10 ms, with rumble and hum under about 100 Hz taken out."""
    spectrum = np.fft.rfft(audio)
    spectrum[np.fft.rfftfreq(audio.size, 1 / RATE) < 100] = 0
    audio = np.fft.irfft(spectrum, audio.size)
    frames = audio[: audio.size // FRAME * FRAME].reshape(-1, FRAME)
    return 10 * np.log10(np.maximum(np.mean(frames**2, axis=1), 1e-12))


def segments(audio: np.ndarray) -> list[tuple[float, float]]:
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(MODELS / "silero_vad.onnx")
    config.silero_vad.min_silence_duration = 0.1
    config.silero_vad.min_speech_duration = 0.1
    config.sample_rate = RATE
    vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)
    padded = np.concatenate([audio, np.zeros(RATE, np.float32)])
    for i in range(0, padded.size - BLOCK + 1, BLOCK):
        vad.accept_waveform(padded[i : i + BLOCK])
    vad.flush()
    out = []
    while not vad.empty():
        start = vad.front.start
        out.append((start / RATE, min(start + len(vad.front.samples), audio.size) / RATE))
        vad.pop()
    return out


def split(row: dict, result, found: list, level: np.ndarray) -> tuple[float | None, float]:
    """For a correction: where its first sentence ends, and how long the pause after it is."""
    words = [t for t, token in zip(result.timestamps, result.tokens, strict=True) if token[:1] in " ▁"]
    first = len(normalise(row["text"].split(". ")[0]).split())
    if len(words) <= first:
        return None, 0.0
    second = words[first]  # when the recogniser puts the first word of what follows
    gaps = [(a[1], b[0]) for a, b in zip(found, found[1:], strict=False)]
    near = [(end, begin) for end, begin in gaps if abs(begin - second) <= 0.35]
    if near:
        end, begin = min(near, key=lambda g: abs(g[1] - second))
        return round(end, 2), round(begin - end, 2)
    low = max(round((second - 0.3) * 100), 0)  # no pause: the quietest moment just before
    return round((low + int(np.argmin(level[low : round(second * 100) + 5]))) / 100, 2), 0.0


def measure(rec, row: dict, floor: float) -> dict:
    audio, _ = sf.read(CLIPS / f"{row['id']}.wav", dtype="float32")
    level, found = levels(audio), segments(audio)
    stream = rec.create_stream()
    stream.accept_waveform(RATE, np.concatenate([audio, np.zeros(RATE // 2, np.float32)]))
    rec.decode_stream(stream)
    times, text = list(stream.result.timestamps), stream.result.text
    loud = level > floor
    # runs of at least 30 ms above the room, so that single clicks do not count
    runs = [i for i in range(loud.size - 2) if loud[i : i + 3].all()]
    low = found[0][0] - 0.15 if found else 0.0
    high = found[-1][1] + 0.25 if found else audio.size / RATE
    inside = [i for i in runs if low <= i / 100 <= high]
    heard, said = normalise(text).split(), normalise(row["text"]).split()
    bounds = None
    if inside and found:
        bounds = (min(inside[0] / 100, found[0][0]), min((inside[-1] + 3) / 100, found[-1][1]))
    out = {
        "id": row["id"],
        "text": text,
        "new": bounds and (round(bounds[0], 2), round(bounds[1], 2)),
        "tokens": (times[0], times[-1]) if times else None,
        "cut": bool(found) and found[0][0] < 0.15 and float(level[:5].mean()) > floor,
        "first_word": bool(heard) and heard[0] == said[0],
        "exact": heard == said,
    }
    if row["kind"] == "correction":
        out["first_end_s"], out["pause_s"] = split(row, stream.result, found, level)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    listed = CLIPS / "clips.jsonl"
    rows = [json.loads(line) for line in listed.read_text(encoding="utf-8").splitlines()]
    noise, _ = sf.read(CLIPS / "noise.wav", dtype="float32")
    floor = float(np.percentile(levels(noise), 95)) + 6
    rec = Parakeet()._recognizer
    found = [measure(rec, row, floor) for row in rows]
    FOUND.parent.mkdir(parents=True, exist_ok=True)
    FOUND.write_text("".join(json.dumps(f) + "\n" for f in found), encoding="utf-8")
    print(f"room floor used {floor:.1f} dB")
    moved = {"start": [], "end": []}
    for row, f in zip(rows, found, strict=True):
        new = f["new"]
        if not new:
            print(f"{f['id']}: no speech found")
            continue
        moved["start"].append(new[0] - row.get("peak_start_s", row["start_s"]))
        moved["end"].append(new[1] - row.get("peak_end_s", row["end_s"]))
        if f["tokens"] and not -0.5 < f["tokens"][0] - new[0] < 0.3:
            print(f"{f['id']}: first token {f['tokens'][0]:.2f} far from start {new[0]:.2f}")
    for name, values in moved.items():
        big = sum(abs(v) > 0.15 for v in values)
        print(f"{name}: median change {np.median(values):+.2f} s, {big} of {len(values)} moved > 0.15 s")
    print("cut off at the start:", [f["id"] for f in found if f["cut"]])
    print("first word not recognised:", [f["id"] for f in found if not f["first_word"]])
    for f in found:
        if "first_end_s" in f:
            print(f"{f['id']}: first_end {f['first_end_s']} pause {f['pause_s']}")
    if args.write:
        for row, f in zip(rows, found, strict=True):
            row.setdefault("peak_start_s", row["start_s"])
            row.setdefault("peak_end_s", row["end_s"])
            if f["new"]:
                row["start_s"], row["end_s"] = f["new"]
            if "first_end_s" in f:
                row["first_end_s"], row["pause_s"] = f["first_end_s"], f["pause_s"]
        part = listed.with_suffix(".jsonl.part")
        part.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        part.replace(listed)
        print("written")


if __name__ == "__main__":
    main()
