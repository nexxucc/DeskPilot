import numpy as np

from deskpilot.listen.bounds import speech_bounds

RATE = 16000


def clip(noise: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    audio = rng.normal(0, noise, RATE * 2).astype(np.float32)
    t = np.arange(RATE // 2) / RATE
    audio[RATE // 2 : RATE] += (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    return audio


def test_finds_the_tone_in_a_quiet_clip():
    assert speech_bounds(clip(0.0005), RATE) == (0.5, 1.0)


def test_noise_does_not_stretch_the_bounds():
    assert speech_bounds(clip(0.01), RATE) == (0.5, 1.0)


def test_silence_has_no_bounds():
    assert speech_bounds(np.zeros(RATE, dtype=np.float32), RATE) is None
    assert speech_bounds(np.zeros(10, dtype=np.float32), RATE) is None
