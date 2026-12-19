"""Where speech starts and ends in a recorded clip. The end starts the latency clock."""

from __future__ import annotations

import numpy as np

FRAME_S = 0.01


def speech_bounds(
    audio: np.ndarray, sample_rate: int, below_peak_db: float = 30.0, above_noise_db: float = 10.0
) -> tuple[float, float] | None:
    """Start and end, in seconds, of the frames that stand out from the recording.

    A frame counts when it is within ``below_peak_db`` of the loudest one. In a noisy
    recording the bar is raised to ``above_noise_db`` over the quiet frames, but never
    above 20 dB under the peak, so that a clip with almost no silence keeps its words.
    """
    frame = round(sample_rate * FRAME_S)
    n = audio.size // frame
    if n == 0:
        return None
    level = np.sqrt(np.mean(np.square(audio[: n * frame], dtype=np.float64).reshape(n, frame), axis=1))
    peak = level.max()
    if peak <= 0:
        return None
    noise = np.percentile(level, 10) * 10 ** (above_noise_db / 20)
    threshold = max(peak * 10 ** (-below_peak_db / 20), min(noise, peak * 0.1))
    loud = np.flatnonzero(level >= threshold)
    return float(loud[0] * frame / sample_rate), float((loud[-1] + 1) * frame / sample_rate)
