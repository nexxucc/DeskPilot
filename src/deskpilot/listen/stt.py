"""Parakeet TDT 0.6B and the Silero pause detector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import sherpa_onnx

from deskpilot.listen.audio import RATE

MODELS = Path(__file__).parents[3] / "data/models"


class Parakeet:
    def __init__(self, models: Path = MODELS, threads: int = 4) -> None:
        folder = models / "parakeet-v2"
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(next(folder.rglob("encoder*.onnx"))),
            decoder=str(next(folder.rglob("decoder*.onnx"))),
            joiner=str(next(folder.rglob("joiner*.onnx"))),
            tokens=str(next(folder.rglob("tokens.txt"))),
            num_threads=threads,
            model_type="nemo_transducer",
        )
        self(np.zeros(RATE, np.float32))  # the first decode is slow

    def __call__(self, audio: np.ndarray) -> str:
        stream = self._recognizer.create_stream()
        stream.accept_waveform(RATE, audio)
        self._recognizer.decode_stream(stream)
        return stream.result.text


class PauseDetector:
    """True while there is speech; turns False once it has been quiet for `pause_ms`."""

    def __init__(self, models: Path = MODELS, pause_ms: int = 200) -> None:
        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(models / "silero_vad.onnx")
        config.silero_vad.min_silence_duration = pause_ms / 1000
        config.silero_vad.min_speech_duration = 0.1
        config.sample_rate = RATE
        config.num_threads = 1
        self._vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)

    def __call__(self, block: np.ndarray) -> bool:
        self._vad.accept_waveform(block)
        speaking = self._vad.is_speech_detected()
        while not self._vad.empty():  # finished segments are not used
            self._vad.pop()
        return speaking
