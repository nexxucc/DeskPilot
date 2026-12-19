"""Time hosted whisper-large-v3-turbo on the CC BY command clips, decoded once at the pause.

Live calls with a hard budget of their own: 60 per 24 hours, 8 per minute, no retries, stop on 429.
One request per clip carries the audio up to the report of the 200 ms pause; the delay for the
other pause lengths adds the same request time to their own report times.

First:  python bench/speech/whisper.py --probe      (one call; prints the rate-limit headers)
Then:   python bench/speech/whisper.py
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time

import httpx
import numpy as np
import soundfile as sf
from offline import PAUSES_MS, app_names, pauses
from stt import DATA, OUT, RATE, ROOT, TAIL_S, add_noise, clips, load

from deskpilot.listen.apps import fix_app_name
from deskpilot.listen.text import canonical, word_errors

URL = "https://api.groq.com/openai/v1/audio/transcriptions"
MODEL = "whisper-large-v3-turbo"
LEDGER = DATA / "api-ledger-audio.jsonl"
RESULTS = OUT / "whisper.commands.pause.jsonl"
MAX_DAY, MAX_MINUTE = 60, 8
CLEAN, NOISY = 40, 20  # the noisy clips are the first of the clean ones


def api_key() -> str:
    key = os.environ.get("GROQ_API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "GROQ_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise SystemExit("GROQ_API_KEY is not set")
    return key


def reserve() -> None:
    """Wait for a free slot in the minute, record the call, or stop at the daily cap."""
    while True:
        now = time.time()
        lines = LEDGER.read_text().splitlines() if LEDGER.exists() else []
        times = [json.loads(line)["t"] for line in lines]
        day = [t for t in times if now - t < 86_400]
        if len(day) >= MAX_DAY:
            raise SystemExit(f"audio budget used up: {len(day)} calls in 24 h")
        minute = sorted(t for t in day if now - t < 60)
        if len(minute) < MAX_MINUTE:
            break
        time.sleep(minute[0] + 60.1 - now)
    with LEDGER.open("a") as f:
        f.write(json.dumps({"t": time.time(), "purpose": "p0-6-whisper"}) + "\n")


def cut(audio: np.ndarray, end_s: float, noise: bool, key: str, bounds) -> dict:
    """Pause report points for every pause length, and the audio to send."""
    audio = np.concatenate([audio, np.zeros(int(TAIL_S * RATE), np.float32)])
    if noise:
        audio = add_noise(audio, bounds, key)
    reports = {}
    for pause_ms in PAUSES_MS:
        fired, still_speaking = pauses(audio, pause_ms)
        missed = not fired or still_speaking
        end, cost = (audio.size, 0.0) if missed else fired[-1]
        reports[pause_ms] = {
            "end": end,
            "missed": missed,
            "mid_sentence": any(at / RATE < end_s - 0.05 for at, _ in fired),
            "before_request_s": end / RATE - end_s + cost,
        }
    wav = io.BytesIO()
    sf.write(wav, audio[: reports[200]["end"]], RATE, format="WAV", subtype="PCM_16")
    return {"reports": reports, "wav": wav.getvalue()}


def send(client: httpx.Client, wav: bytes) -> tuple[str, float, dict]:
    reserve()
    began = time.perf_counter()
    reply = client.post(
        URL,
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"model": MODEL, "language": "en", "temperature": "0", "response_format": "json"},
    )
    took = time.perf_counter() - began
    if reply.status_code != 200:
        raise SystemExit(f"stopped: HTTP {reply.status_code} {reply.text[:200]}")
    limits = {k: v for k, v in reply.headers.items() if k.startswith("x-ratelimit")}
    return reply.json()["text"], took, limits


def summary(rows: list[dict]) -> None:
    for noise in (False, True):
        for pause_ms in PAUSES_MS:
            part = [r for r in rows if r["noise"] == noise and r["pause_ms"] == pause_ms]
            if not part:
                continue
            # The first request of a run also opens the connection, so it is not timed.
            delays = [r["delay_s"] for r in part if r["delay_s"] is not None]
            requests = [r["request_s"] for r in part if not r["cold"]]
            out = {
                "n": len(part),
                "exact_pct": round(100 * np.mean([r["exact"] for r in part]), 1),
                "usable_pct": round(100 * np.mean([r["usable"] for r in part]), 1),
                "wer_pct": round(100 * sum(r["errors"] for r in part) / sum(r["words"] for r in part), 1),
                "mid_sentence_pct": round(100 * np.mean([r["mid_sentence"] for r in part]), 1),
                "delay_p50_ms": int(1000 * np.percentile(delays, 50)),
                "delay_p95_ms": int(1000 * np.percentile(delays, 95)),
                "request_p50_ms": int(1000 * np.percentile(requests, 50)),
            }
            print("noisy" if noise else "clean", pause_ms, json.dumps(out))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in RESULTS.read_text().splitlines()] if RESULTS.exists() else []
    done = {(r["id"], r["noise"]) for r in rows}
    items = clips("commands", CLEAN)
    todo = [(item, False) for item in items] + [(item, True) for item in items[:NOISY]]
    todo = [(item, noise) for item, noise in todo if (item[0], noise) not in done]
    if args.probe:
        todo = todo[:1]
    headers = {"authorization": f"Bearer {api_key()}"}
    with httpx.Client(headers=headers, timeout=20) as client:
        for index, ((key, path, reference, bounds), noise) in enumerate(todo):
            prepared = cut(load(path), bounds[1], noise, key, bounds)
            text, took, limits = send(client, prepared["wav"])
            if index == 0:
                print("limits", json.dumps(limits))
            errors, words = word_errors(reference, text)
            new = []
            for pause_ms, report in prepared["reports"].items():
                delay = None if report["missed"] else report["before_request_s"] + took
                new.append(
                    {
                        "id": key,
                        "noise": noise,
                        "pause_ms": pause_ms,
                        "reference": reference,
                        "text": text,
                        "errors": errors,
                        "words": words,
                        "exact": canonical(reference) == canonical(text),
                        "usable": word_errors(reference, fix_app_name(text, list(app_names())))[0] == 0,
                        "mid_sentence": report["mid_sentence"],
                        "cold": index == 0,
                        "request_s": round(took, 4),
                        "delay_s": None if delay is None or index == 0 else round(delay, 3),
                    }
                )
            rows += new
            with RESULTS.open("a") as f:
                f.writelines(json.dumps(r) + "\n" for r in new)
    if not args.probe:
        summary(rows)


if __name__ == "__main__":
    main()
