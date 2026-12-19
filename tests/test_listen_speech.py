"""The whole listening path on recordings. Skipped where the models and clips are not present."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from deskpilot.listen.audio import BLOCK, RATE
from deskpilot.listen.speech import Listener
from deskpilot.listen.stt import MODELS, Parakeet, PauseDetector

CLIPS = Path(__file__).parents[1] / "data/speech-clips/voice-commands"
pytestmark = pytest.mark.skipif(
    not (MODELS / "parakeet-v2").exists() or not CLIPS.exists(), reason="no models or recordings"
)


def test_recorded_sentence_becomes_stable_then_final():
    soundfile = pytest.importorskip("soundfile")
    lists = Path(__file__).parents[1] / "bench/speech"
    with (lists / "commands.jsonl").open(encoding="utf-8") as f:
        clip = next(r for r in map(json.loads, f) if r["text"] == "Scroll down.")
    samples, _ = soundfile.read(CLIPS / f"{clip['id']}.wav", dtype="float32")
    samples = np.concatenate([samples, np.zeros(2 * RATE, np.float32)])
    out = []
    with ThreadPoolExecutor(1) as pool:
        listener = Listener(PauseDetector(), Parakeet(), pool)
        for i in range(0, len(samples) - BLOCK + 1, BLOCK):
            out += listener.feed(samples[i : i + BLOCK], i * 10**9 // RATE)
            for _, job, _ in list(listener._jobs):
                job.result()  # the recording plays faster than real time
    final = next(intent for intent in out if intent.state == "FINAL")
    assert final.text.lower().strip(".") == "scroll down"
    assert "STABLE" in [intent.state for intent in out]
