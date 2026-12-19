"""Decode the whole utterance with an offline model once the voice detector reports a pause.

For each pause length the detector hears the clip in 32 ms windows, as from a microphone. Each
time it reports the pause, the audio so far would be decoded. The text that counts is the one
from the last report. Delay = true end of speech to that report, plus detector and decode time.

Timing run:    python bench/speech/offline.py MODEL --set commands [--noise]
Accuracy only: add --jobs 4 (timings from parallel runs are not reported)
Writes one JSON line per clip and pause to data/tmp/stt/.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import sherpa_onnx
from stt import DATA, HERE, OUT, RATE, TAIL_S, add_noise, clips, load

from deskpilot.listen.apps import fix_app_name
from deskpilot.listen.bounds import speech_bounds
from deskpilot.listen.text import canonical, word_errors

PAUSES_MS = (150, 200, 300)
WINDOW = 512


def recogniser(model: str, threads: int) -> sherpa_onnx.OfflineRecognizer:
    folder = DATA / "models" / model
    tokens = str(next(folder.rglob("tokens.txt")))

    def part(pattern: str) -> str:
        return str(next(folder.rglob(pattern)))

    if model.startswith("moonshine"):
        return sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
            encoder=part("encoder*.ort"),
            decoder=part("decoder*.ort"),
            tokens=tokens,
            num_threads=threads,
        )
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=part("encoder*.onnx"),
        decoder=part("decoder*.onnx"),
        joiner=part("joiner*.onnx"),
        tokens=tokens,
        num_threads=threads,
        model_type="nemo_transducer",
    )


def detector(pause_ms: int) -> sherpa_onnx.VoiceActivityDetector:
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(DATA / "models/silero_vad.onnx")
    config.silero_vad.min_silence_duration = pause_ms / 1000
    config.silero_vad.min_speech_duration = 0.1
    config.sample_rate = RATE
    config.num_threads = 1
    return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)


def pauses(audio: np.ndarray, pause_ms: int) -> tuple[list[tuple[int, float]], bool]:
    """``([(samples heard, detector cost)], speech still going at the end)``."""
    vad = detector(pause_ms)
    fired, speaking = [], False
    for i in range(0, audio.size - WINDOW + 1, WINDOW):
        began = time.perf_counter()
        vad.accept_waveform(audio[i : i + WINDOW])
        now = vad.is_speech_detected()
        cost = time.perf_counter() - began
        if speaking and not now:
            fired.append((i + WINDOW, cost))
        speaking = now
    return fired, speaking


def decode(rec, audio: np.ndarray) -> tuple[str, float]:
    began = time.perf_counter()
    stream = rec.create_stream()
    stream.accept_waveform(RATE, audio)
    rec.decode_stream(stream)
    return stream.result.text, time.perf_counter() - began


@cache
def app_names() -> tuple[str, ...]:
    """The speaker's applications (names used anywhere in the command set) plus this machine's.

    Taking them from the command set makes the score an upper bound.
    """
    names = set()
    with (HERE / "commands.jsonl").open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            if row["kind"] in ("launch_app", "focus_app", "close_app"):
                # A run of capitalised words that does not start the sentence.
                names.update(re.findall(r"(?<=[a-z,] )(?:[A-Z][\w-]*)(?: [A-Z][\w-]*)*", row["text"]))
    for base in (Path("/usr/share/applications"), Path.home() / ".local/share/applications"):
        for path in base.glob("*.desktop"):
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            names.update([line[5:] for line in lines if line.startswith("Name=")][:1])
    return tuple(sorted(names))


def run_clip(rec, key: str, audio: np.ndarray, reference: str, bounds, noise: bool) -> list[dict]:
    bounds = bounds or speech_bounds(audio, RATE) or (0.0, audio.size / RATE)
    audio = np.concatenate([audio, np.zeros(int(TAIL_S * RATE), np.float32)])
    if noise:
        audio = add_noise(audio, bounds, key)
    rows = []
    for pause_ms in PAUSES_MS:
        fired, still_speaking = pauses(audio, pause_ms)
        # A report before the true end of speech means the pause was inside the sentence.
        mid = any(at / RATE < bounds[1] - 0.05 for at, _ in fired)
        missed = not fired or still_speaking
        end, vad_cost = (audio.size, 0.0) if missed else fired[-1]
        text, cost = decode(rec, audio[:end])
        errors, words = word_errors(reference, text)
        fixed = fix_app_name(text, list(app_names()))
        rows.append(
            {
                "id": key,
                "pause_ms": pause_ms,
                "reference": reference,
                "text": text,
                "errors": errors,
                "words": words,
                "exact": canonical(reference) == canonical(text),
                "usable": word_errors(reference, fixed)[0] == 0,
                "mid_sentence": mid,
                "missed": missed,
                "delay_s": None if missed else round(end / RATE - bounds[1] + vad_cost + cost, 3),
                "decode_s": round(cost, 4),
            }
        )
    return rows


_worker: dict = {}


def _start(model: str, threads: int, noise: bool) -> None:
    _worker.update(rec=recogniser(model, threads), noise=noise)


def _one(item: tuple) -> list[dict]:
    key, path, reference, bounds = item
    return run_clip(_worker["rec"], key, load(path), reference, bounds, _worker["noise"])


def summary(rows: list[dict], timed: bool) -> dict:
    out = {}
    for pause_ms in PAUSES_MS:
        part = [r for r in rows if r["pause_ms"] == pause_ms]
        one = {
            "n": len(part),
            "exact_pct": round(100 * np.mean([r["exact"] for r in part]), 1),
            "usable_pct": round(100 * np.mean([r["usable"] for r in part]), 1),
            "wer_pct": round(100 * sum(r["errors"] for r in part) / sum(r["words"] for r in part), 1),
            "mid_sentence_pct": round(100 * np.mean([r["mid_sentence"] for r in part]), 1),
            "missed": sum(r["missed"] for r in part),
        }
        if timed:
            for name, field in (("delay", "delay_s"), ("decode", "decode_s")):
                values = [r[field] for r in part if r[field] is not None]
                one[f"{name}_p50_ms"], one[f"{name}_p95_ms"] = (
                    int(1000 * v) for v in np.percentile(values, [50, 95])
                )
        out[str(pause_ms)] = one
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--set", default="commands", dest="name")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    items = clips(args.name, args.n)
    start = (args.model, 1 if args.jobs > 1 else args.threads, args.noise)
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs, initializer=_start, initargs=start) as pool:
            rows = [r for part in pool.map(_one, items) for r in part]
    else:
        _start(*start)
        _one(items[0])  # warm-up, not counted
        rows = [r for item in items for r in _one(item)]
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{args.model}.{args.name}.{'noisy' if args.noise else 'clean'}"
    with (OUT / f"{tag}.pause.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    result = summary(rows, timed=args.jobs == 1)
    (OUT / f"{tag}.pause.summary.json").write_text(json.dumps(result), encoding="utf-8")
    print(tag, json.dumps(result))


if __name__ == "__main__":
    main()
