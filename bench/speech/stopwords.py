"""How often the stop matcher fires on recorded speech.

Run: ``python bench/speech/stopwords.py MODEL [--jobs 4]`` with a streaming model
(zipformer-kroko: every partial is tested) or parakeet-v2 (only the whole-clip text, or with
``--rolling`` also the decodes made while speech goes on).

Decoding is done once, in parts short enough to share the machine (``--part 1/4`` .. ``4/4``), and
every transcript is kept. ``--score`` then applies the current matching rule to them in seconds.

Sets: the commands, chatter and stop sentences, and the Google Speech Commands v0.02 test set
(CC BY 4.0, speech_commands_test_set_v0.02.tar.gz from download.tensorflow.org), unpacked
into data/speech-commands-test/files: "stop" must match, every other word must not.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from offline import WINDOW, decode, detector
from offline import recogniser as offline_recogniser
from stt import BLOCK, DATA, OUT, RATE, clips, load, recogniser

from deskpilot.listen.rolling import Rolling
from deskpilot.listen.stop import is_stop

LEAD_S, TAIL_S = 0.5, 2.0
_worker: dict = {}


def items() -> list[tuple]:
    """``(set, id, file)``."""
    out = []
    for name in ("commands", "chatter", "stops"):
        out += [(name, key, path) for key, path, _, _ in clips(name, 10**6)]
    for path in sorted((DATA / "speech-commands-test/files").glob("*/*.wav")):
        word = path.parent.name
        name = "gsc-stop" if word == "stop" else "gsc-other"
        out.append((name, f"{word}/{path.stem}", path))
    return out


def _start(model: str, rolling: bool) -> None:
    streaming = not model.startswith("parakeet")
    make = recogniser if streaming else offline_recogniser
    _worker.update(rec=make(model, 1), streaming=streaming, rolling=rolling)


def _one(item: tuple) -> dict:
    name, key, path = item
    rec = _worker["rec"]
    silence = lambda s: np.zeros(int(s * RATE), np.float32)  # noqa: E731
    audio = np.concatenate([silence(LEAD_S), load(path), silence(TAIL_S)])
    stream = rec.create_stream()
    seen: dict[str, None] = {}  # every distinct transcript, in order
    text = ""
    if _worker["streaming"]:
        for i in range(0, audio.size, BLOCK):
            stream.accept_waveform(RATE, audio[i : i + BLOCK])
            while rec.is_ready(stream):
                rec.decode_stream(stream)
            text = rec.get_result(stream)
            seen[text] = None
    else:
        stream.accept_waveform(RATE, audio)
        rec.decode_stream(stream)
        text = stream.result.text
        seen[text] = None
        if _worker["rolling"]:
            vad, roll = detector(200), Rolling()
            for i in range(0, audio.size - WINDOW + 1, WINDOW):
                vad.accept_waveform(audio[i : i + WINDOW])
                span = roll.span(vad.is_speech_detected(), i + WINDOW)
                if span:
                    seen[decode(rec, audio[slice(*span)])[0]] = None
    return {"set": name, "id": key, "text": text, "seen": list(seen)}


def score(tag: str) -> None:
    rows = []
    for path in sorted(OUT.glob(f"{tag}.stopwords.*.jsonl")):
        rows += map(json.loads, path.read_text(encoding="utf-8").splitlines())
    for name in ("commands", "chatter", "stops", "gsc-stop", "gsc-other"):
        part = [r for r in rows if r["set"] == name]
        fired = {"partial": sum(any(map(is_stop, r["seen"])) for r in part)}
        fired["final"] = sum(is_stop(r["text"]) for r in part)
        print(tag, name, "n", len(part), "fired", json.dumps(fired))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--rolling", action="store_true")
    parser.add_argument("--part", default="1/1")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    tag = f"{args.model}{'-rolling' if args.rolling else ''}"
    if not args.score:
        index, parts = map(int, args.part.split("/"))
        start = (args.model, args.rolling)
        with ProcessPoolExecutor(args.jobs, initializer=_start, initargs=start) as pool:
            rows = list(pool.map(_one, items()[index - 1 :: parts], chunksize=16))
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / f"{tag}.stopwords.{index}of{parts}.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    score(tag)


if __name__ == "__main__":
    main()
