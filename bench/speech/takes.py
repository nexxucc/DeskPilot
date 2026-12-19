"""Pick the usable takes, extract them as 16 kHz mono WAV and mark where speech ends.

Run: ``uv run --with pyarrow python bench/speech/takes.py``

Writes ``commands.jsonl``, ``chatter.jsonl`` and ``stops.jsonl`` next to this file. The audio
goes to ``data/speech-clips/`` and never into the repository.

Source: Voice-Command-Sentences by Daniel Rosehill, CC BY 4.0.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

from deskpilot.listen.bounds import speech_bounds

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "data/voice-commands"
AUDIO = ROOT / "data/speech-clips/voice-commands"
RATE = 16000
VAD_MODEL = ROOT / "data/models/silero_vad.onnx"
# Loudness marks this much later than the voice detector are background noise, not speech.
NOISE_GAP_S = 0.2

# Categories whose sentences all act on what is on the screen.
SCREEN_KINDS = {
    "browser",
    "browser_context",
    "close_app",
    "focus_app",
    "gmail",
    "kate_vscode_editing",
    "launch_app",
    "on_screen",
    "open_url",
    "press_keys",
    "text_insertion",
    "web_search",
    "window",
}
SCREEN_SENTENCES = {
    "Close the pop-up.",
    "Carry on in the browser.",
    "Open my latest blog post.",
    "Turn on reduced motion.",
}

# Said on their own, these mean "do not go on". Picked by hand: most sentences that start
# with "stop" or "cancel" are tasks ("Cancel the meeting.", "Stop the Vite dev server.").
STOP_SENTENCES = {
    "Stop, stop.",
    "Hold on.",
    "Cancel that request now.",
    "Hey Jeeves, stop.",
    "Hey Jeeves, No, cancel that.",
    "Jeeves, cancel the last command.",
    "Wait, stop this task.",
    "Stop this task immediately.",
    "Stop typing.",
    "Hold it there.",
    "Hold off on sending.",
    "Stop controlling the browser.",
    "Scratch that.",
}


def group(row: dict) -> str | None:
    text = row["text"]
    if text in STOP_SENTENCES:
        return "stops"
    if row["prompt_kind"] == "chatter":
        return "chatter"
    if row["prompt_kind"] in SCREEN_KINDS or text in SCREEN_SENTENCES:
        return "commands"
    return None


def usable(row: dict) -> bool:
    # A take read differently from its text cannot be scored.
    words = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()  # noqa: E731
    return not row["clipped"] and words(row["spoken_text"]) == words(row["text"])


def lowpass_decimate(audio: np.ndarray, factor: int) -> np.ndarray:
    taps = 32 * factor + 1
    t = np.arange(taps) - taps // 2
    fir = np.sinc(0.9 * t / factor) * np.hamming(taps)
    return np.convolve(audio, fir / fir.sum(), mode="same")[::factor].astype(np.float32)


def voice_end(audio: np.ndarray) -> float | None:
    """End of the last stretch the Silero voice detector calls speech."""
    config = sherpa_onnx.VadModelConfig()
    config.sample_rate = RATE
    config.silero_vad.model = str(VAD_MODEL)
    config.silero_vad.min_silence_duration = 0.25
    config.silero_vad.min_speech_duration = 0.05
    detector = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)
    window = config.silero_vad.window_size
    for i in range(0, audio.size - window, window):
        detector.accept_waveform(audio[i : i + window])
    detector.flush()
    end = None
    while not detector.empty():
        end = (detector.front.start + len(detector.front.samples)) / RATE
        detector.pop()
    return end


def chosen() -> dict[str, dict]:
    """``take id -> row``, one take per sentence."""
    rows = []
    for split in ("train", "test"):
        with (SOURCE / f"meta/{split}.jsonl").open(encoding="utf-8") as f:
            rows += [json.loads(line) for line in f]
    picked: dict[str, dict] = {}
    for row in sorted(rows, key=lambda r: r["id"]):
        name = group(row)
        if name and usable(row):
            picked.setdefault(row["text"], {**row, "group": name})
    return {row["id"]: row for row in picked.values()}


def extract(rows: dict[str, dict]) -> dict[str, dict]:
    import pyarrow.parquet as pq

    AUDIO.mkdir(parents=True, exist_ok=True)
    out = {}
    for shard in sorted((SOURCE / "data").glob("*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=64, columns=["id", "audio"]):
            for item in batch.to_pylist():
                row = rows.get(item["id"])
                # Ids come from downloaded data and become file names.
                if row is None or not re.fullmatch(r"\w+", item["id"]):
                    continue
                audio, rate = sf.read(io.BytesIO(item["audio"]["bytes"]), dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                if rate % RATE:
                    raise ValueError(f"{item['id']}: cannot decimate {rate} Hz")
                audio = lowpass_decimate(audio, rate // RATE)
                bounds = speech_bounds(audio, RATE)
                if bounds is None:
                    continue
                start, end = bounds
                voice = voice_end(audio)
                if voice is not None and end - voice > NOISE_GAP_S:
                    end = voice
                sf.write(AUDIO / f"{item['id']}.wav", audio, RATE, subtype="PCM_16")
                out[item["id"]] = {
                    "id": item["id"],
                    "group": row["group"],
                    "text": row["text"],
                    "kind": row["prompt_kind"],
                    "start_s": round(start, 2),
                    "end_s": round(end, 2),
                    "duration_s": round(audio.size / RATE, 2),
                }
    return out


def main() -> None:
    rows = chosen()
    clips = extract(rows)
    print(f"chosen {len(rows)}, extracted {len(clips)}")
    for name in ("commands", "chatter", "stops"):
        part = sorted((c for c in clips.values() if c["group"] == name), key=lambda c: c["id"])
        with (HERE / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for clip in part:
                f.write(json.dumps({k: v for k, v in clip.items() if k != "group"}) + "\n")
        print(name, len(part))


if __name__ == "__main__":
    main()
