"""Compare local streaming speech-to-text models.

Audio is fed in 20 ms blocks, as a microphone would deliver it. Each block's decoding time is
measured, and the clip is replayed on a clock where a block cannot be processed before it has
been recorded or before the previous one is done. No ``input_finished``: a live microphone
never says it, so trailing silence (or noise) has to push the last words out.

Timing run:    python bench/speech/stt.py MODEL --set commands [--noise]
Accuracy only: add --jobs 4 (timings from parallel runs are not reported)
Writes one JSON line per clip to data/tmp/stt/.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

from deskpilot.listen.bounds import speech_bounds
from deskpilot.listen.text import canonical, word_errors

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
DATA = ROOT / "data"
OUT = DATA / "tmp/stt"
BARGESENSE = Path.home() / "bargesense-data"
RATE = 16000
BLOCK = RATE // 50
TAIL_S = 2.0
SNR_DB = 10.0
SEED = 1


def recogniser(model: str, threads: int) -> sherpa_onnx.OnlineRecognizer:
    folder = DATA / "models" / model

    def part(name: str) -> str:
        found = sorted(folder.rglob(f"{name}*.onnx"), key=lambda p: ("int8" not in p.name, p.name))
        if not found:
            raise FileNotFoundError(f"no {name}*.onnx under {folder}")
        return str(found[0])

    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(next(folder.rglob("tokens.txt"))),
        encoder=part("encoder"),
        decoder=part("decoder"),
        joiner=part("joiner"),
        num_threads=threads,
        sample_rate=RATE,
        decoding_method="greedy_search",
    )


def sample(rows: list, n: int) -> list:
    return random.Random(SEED).sample(rows, min(n, len(rows)))


def clips(name: str, n: int) -> list[tuple[str, Path, str, tuple[float, float] | None]]:
    """``(id, audio file, reference text, speech bounds if already marked)``."""
    if name in ("commands", "chatter", "stops"):
        with (HERE / f"{name}.jsonl").open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        folder = DATA / "speech-clips/voice-commands"
        return [
            (r["id"], folder / f"{r['id']}.wav", r["text"], (r["start_s"], r["end_s"]))
            for r in sample(rows, n)
        ]
    if name == "talk2agent":
        # References are the written task, so a reader's wording differs a little from them.
        folder = DATA / "talk2agent/osworld/human_recordings"
        with (folder / "manifest.jsonl").open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        return [(r["recording_id"], folder / r["audio"], r["instruction"], None) for r in sample(rows, n)]
    if name == "hiacc":
        # Indian-accented adults. Only lines written wholly in English, four words or more.
        base = BARGESENSE / "raw/acc-hinglish/adult/transcription"
        texts = {}
        for path in sorted(base.glob("*.txt")):
            for line in path.read_text(encoding="utf-8").splitlines():
                wav, _, text = line.partition(",")
                if re.fullmatch(r"[A-Za-z0-9 ,.?!'-]+", text.strip()) and len(text.split()) >= 4:
                    texts[wav.strip()] = text.strip()
        audio = {p.name: p for p in (BARGESENSE / "interim/16k/acc-hinglish").rglob("*.wav")}
        rows = [(wav, audio[wav], texts[wav], None) for wav in sorted(texts) if wav in audio]
        return sample(rows, n)
    raise ValueError(name)


def load(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != RATE:
        t = np.arange(int(audio.size * RATE / rate)) * rate / RATE
        if rate > RATE:  # low-pass first
            k = np.arange(-64, 65)
            fir = np.sinc(0.9 * RATE / rate * k) * np.hamming(k.size)
            audio = np.convolve(audio, fir / fir.sum(), mode="same")
        audio = np.interp(t, np.arange(audio.size), audio).astype(np.float32)
    return audio


def add_noise(audio: np.ndarray, bounds: tuple[float, float], key: str) -> np.ndarray:
    """Mix in a room recording at SNR_DB below the speech, chosen by the clip id."""
    rng = random.Random(f"{SEED}:{key}")
    path = rng.choice(sorted((BARGESENSE / "noise").glob("*.wav")))
    start = rng.randrange(sf.info(path).frames - audio.size)
    noise, _ = sf.read(path, start=start, frames=audio.size, dtype="float32")
    speech = audio[int(bounds[0] * RATE) : int(bounds[1] * RATE)]
    gain = np.sqrt(np.mean(speech**2) / max(np.mean(noise**2), 1e-12)) * 10 ** (-SNR_DB / 20)
    return (audio + gain * noise).astype(np.float32)


def run_clip(rec, key: str, audio: np.ndarray, reference: str, bounds, noise: bool) -> dict:
    bounds = bounds or speech_bounds(audio, RATE) or (0.0, audio.size / RATE)
    audio = np.concatenate([audio, np.zeros(int(TAIL_S * RATE), np.float32)])
    if noise:
        audio = add_noise(audio, bounds, key)
    stream = rec.create_stream()
    clock = busy = 0.0
    text, changed_at = "", None
    for i in range(0, audio.size, BLOCK):
        block = audio[i : i + BLOCK]
        began = time.perf_counter()
        stream.accept_waveform(RATE, block)
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        partial = rec.get_result(stream)
        cost = time.perf_counter() - began
        busy += cost
        clock = max(clock, (i + block.size) / RATE) + cost
        if canonical(partial) != canonical(text):
            text, changed_at = partial, clock
    errors, words = word_errors(reference, text)
    return {
        "id": key,
        "reference": reference,
        "text": text,
        "errors": errors,
        "words": words,
        "exact": canonical(reference) == canonical(text),
        "final_delay_s": None if changed_at is None else round(changed_at - bounds[1], 3),
        "busy_s": busy,
        "audio_s": audio.size / RATE,
    }


_worker: dict = {}


def _start(model: str, threads: int, noise: bool) -> None:
    _worker.update(rec=recogniser(model, threads), noise=noise)


def _one(item: tuple) -> dict:
    key, path, reference, bounds = item
    return run_clip(_worker["rec"], key, load(path), reference, bounds, _worker["noise"])


def summary(rows: list[dict], timed: bool) -> dict:
    out = {
        "n": len(rows),
        "exact_pct": round(100 * np.mean([r["exact"] for r in rows]), 1),
        "wer_pct": round(100 * sum(r["errors"] for r in rows) / sum(r["words"] for r in rows), 1),
    }
    if timed:
        out["rtf"] = round(sum(r["busy_s"] for r in rows) / sum(r["audio_s"] for r in rows), 3)
        delays = [r["final_delay_s"] for r in rows if r["exact"] and r["final_delay_s"] is not None]
        if delays:
            out["delay_p50_ms"], out["delay_p95_ms"] = (
                int(1000 * v) for v in np.percentile(delays, [50, 95])
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--set", default="commands", dest="name")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    items = clips(args.name, args.n)
    start = (args.model, 1 if args.jobs > 1 else args.threads, args.noise)
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs, initializer=_start, initargs=start) as pool:
            rows = list(pool.map(_one, items))
    else:
        _start(*start)
        _one(items[0])  # warm-up, not counted
        rows = [_one(item) for item in items]
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{args.model}.{args.name}.{'noisy' if args.noise else 'clean'}"
    with (OUT / f"{tag}.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    result = summary(rows, timed=args.jobs == 1)
    (OUT / f"{tag}.summary.json").write_text(json.dumps(result), encoding="utf-8")
    print(tag, json.dumps(result))


if __name__ == "__main__":
    main()
