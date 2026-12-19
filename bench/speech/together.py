"""Does the streaming model slow the offline one when both listen at once?

Run: ``python bench/speech/together.py --pause 200 --part 1/5`` .. ``5/5``, then ``--report``.
``--user`` plays your own benchmark and stop clips (data/user-voice) instead of the command set.
"Stop after" is the end of speech to the first transcript that the stop matcher accepts.

Three processes, fed on the shared monotonic clock as from a live microphone: parakeet with the
pause detector, kroko on 20 ms blocks, and a busy loop standing in for screen capture. Every clip
is played three times in a row, so that drift hits all alike: parakeet alone, with kroko, and
parakeet also decoding what has been said so far while speech goes on ("rolling"). CPU is the
process time of the two recognisers over the clip, the load loop not included.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time

import numpy as np
from offline import WINDOW, decode, detector, recogniser
from stt import BLOCK, DATA, OUT, RATE, clips, load
from stt import recogniser as streaming_recogniser

from deskpilot.listen.rolling import Rolling
from deskpilot.listen.stop import is_stop

LOAD_SHARE, LOAD_PERIOD_S = 0.18, 0.02
TAIL_S = 1.0
MODES = ("alone", "kroko", "rolling")


def wait_until(at: float) -> None:
    time.sleep(max(0.0, at - time.monotonic()))


def audio_of(path) -> np.ndarray:
    return np.concatenate([load(path), np.zeros(int(TAIL_S * RATE), np.float32)])


def capture_load() -> None:
    while mp.parent_process().is_alive():  # never outlive a run that was killed
        began = time.monotonic()
        while time.monotonic() - began < LOAD_SHARE * LOAD_PERIOD_S:
            pass
        wait_until(began + LOAD_PERIOD_S)


def offline_worker(pause_ms: int, inbox, out) -> None:
    rec = recogniser("parakeet-v2", 4)
    decode(rec, np.zeros(RATE, np.float32))
    out.put("ready")
    for path, start, end_s, rolling in iter(inbox.get, None):
        audio, vad, roll = audio_of(path), detector(pause_ms), Rolling()
        speaking, delay, text, stop_after = False, None, "", None
        used = time.process_time()
        for i in range(0, audio.size - WINDOW + 1, WINDOW):
            wait_until(start + (i + WINDOW) / RATE)
            vad.accept_waveform(audio[i : i + WINDOW])
            now = vad.is_speech_detected()
            if speaking and not now:
                text, _ = decode(rec, audio[: i + WINDOW])
                delay = time.monotonic() - start - end_s
                if stop_after is None and is_stop(text):
                    stop_after = delay
            speaking = now
            span = roll.span(now, i + WINDOW) if rolling else None
            # Behind the microphone already: skip, rather than fall further behind.
            if span and time.monotonic() < start + (i + 2 * WINDOW) / RATE:
                partial, _ = decode(rec, audio[slice(*span)])
                if stop_after is None and is_stop(partial):
                    stop_after = time.monotonic() - start - end_s
        out.put((None if speaking else delay, text, time.process_time() - used, stop_after))


def streaming_worker(inbox, out) -> None:
    rec = streaming_recogniser("zipformer-kroko", 1)
    out.put("ready")
    for path, start, end_s in iter(inbox.get, None):
        audio, stream, lag = audio_of(path), rec.create_stream(), 0.0
        used, stop_after = time.process_time(), None
        for i in range(0, audio.size, BLOCK):
            block = audio[i : i + BLOCK]
            due = start + (i + block.size) / RATE
            wait_until(due)
            stream.accept_waveform(RATE, block)
            while rec.is_ready(stream):
                rec.decode_stream(stream)
            if stop_after is None and is_stop(rec.get_result(stream)):
                stop_after = time.monotonic() - start - end_s
            lag = max(lag, time.monotonic() - due)
        out.put((lag, time.process_time() - used, stop_after))


def playlist(user: bool, n: int) -> list[tuple]:
    """``(id, audio file, end of speech)``."""
    if not user:
        return [(key, path, bounds[1]) for key, path, _, bounds in clips("commands", n)]
    folder = DATA / "user-voice"
    with (folder / "clips.jsonl").open(encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if r["kind"] in ("benchmark", "stop")]
    return [(r["id"], folder / f"{r['id']}.wav", r["end_s"]) for r in rows]


def report(tag: str, pause: int) -> None:
    rows = []
    for path in sorted(OUT.glob(f"{tag}.*of*.jsonl")):
        rows += map(json.loads, path.read_text(encoding="utf-8").splitlines())
    for mode in MODES:
        part = [r for r in rows if r["mode"] == mode]
        delays = [r["delay_s"] for r in part if r["delay_s"] is not None]
        p50, p95 = (int(1000 * v) for v in np.percentile(delays, [50, 95]))
        cores = sum(r["cpu_s"] for r in part) / sum(r["audio_s"] for r in part)
        print(f"pause {pause} {mode} n {len(delays)} delay p50 {p50} p95 {p95} cores {cores:.2f}")
        for name in ("stop_after_s", "kroko_stop_after_s"):
            hits = [r[name] for r in part if r.get(name) is not None]
            if hits:
                p50, p95 = (int(1000 * v) for v in np.percentile(hits, [50, 95]))
                print(f"  {name} n {len(hits)} p50 {p50} p95 {p95} ms")
    lags = [r["kroko_lag_s"] for r in rows if r["mode"] == "kroko"]
    print(f"kroko worst lag per clip p50 {int(1000 * np.median(lags))} max {int(1000 * max(lags))} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pause", type=int, default=200)
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--part", default="1/1")
    parser.add_argument("--user", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    tag = f"together{'.user' if args.user else ''}.{args.pause}"
    if args.report:
        report(tag, args.pause)
        return
    index, parts = map(int, args.part.split("/"))
    ctx = mp.get_context("spawn")
    off_in, off_out, live_in, live_out = (ctx.Queue() for _ in range(4))
    workers = [
        ctx.Process(target=offline_worker, args=(args.pause, off_in, off_out), daemon=True),
        ctx.Process(target=streaming_worker, args=(live_in, live_out), daemon=True),
        ctx.Process(target=capture_load, daemon=True),
    ]
    for worker in workers:
        worker.start()
    assert off_out.get(timeout=120) == "ready" and live_out.get(timeout=120) == "ready"
    rows = []
    for n, (key, path, end_s) in enumerate(playlist(args.user, args.n)[index - 1 :: parts]):
        for k in range(len(MODES)):
            mode = MODES[(n + k) % len(MODES)]
            start = time.monotonic() + 0.1
            off_in.put((path, start, end_s, mode == "rolling"))
            if mode == "kroko":
                live_in.put((path, start, end_s))
            delay, text, cpu, stop_after = off_out.get(timeout=60)
            lag = live_stop = None
            if mode == "kroko":
                lag, live_cpu, live_stop = live_out.get(timeout=60)
                cpu += live_cpu
            seconds = load(path).size / RATE + TAIL_S
            row = {"id": key, "mode": mode, "delay_s": delay, "text": text, "kroko_lag_s": lag}
            row |= {"stop_after_s": stop_after, "kroko_stop_after_s": live_stop}
            rows.append({**row, "cpu_s": cpu, "audio_s": seconds})
    off_in.put(None)
    live_in.put(None)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{tag}.{index}of{parts}.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{tag} part {args.part}: {len(rows)} rows")


if __name__ == "__main__":
    main()
