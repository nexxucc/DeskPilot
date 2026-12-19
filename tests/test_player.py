import json

import numpy as np
import pytest
import soundfile as sf

from bench import player


def _speech(seed: int, lead_s=0.3, talk_s=0.5, tail_s=0.4):
    rng = np.random.default_rng(seed)
    talk = (rng.standard_normal(int(talk_s * player.RATE)) * 3000).astype(np.int16)
    silence = [np.zeros(int(s * player.RATE), dtype=np.int16) for s in (lead_s, tail_s)]
    return np.concatenate([silence[0], talk, silence[1]])


def test_speech_bounds():
    start, end = player.speech_bounds(_speech(0))
    assert start == pytest.approx(0.3, abs=0.02) and end == pytest.approx(0.8, abs=0.02)
    with pytest.raises(ValueError):
        player.speech_bounds(np.zeros(player.RATE, dtype=np.int16))


def test_join_leaves_the_gap_between_speech_and_reports_the_last_end():
    audio, end_s = player.join([_speech(1), _speech(2)], gap_ms=150)
    assert end_s == pytest.approx(0.3 + 0.5 + 0.15 + 0.5, abs=0.04)
    assert len(audio) / player.RATE == pytest.approx(end_s + 0.4, abs=0.04)


def test_find_locates_a_quieter_copy():
    clip = _speech(3)
    recording = np.concatenate([np.zeros(1234, dtype=np.int16), clip // 2, np.zeros(500, dtype=np.int16)])
    offset, match = player.find(recording, clip)
    assert offset == 1234 and match > 0.99
    assert player.find(_speech(4), clip)[1] < 0.5


def test_utterance_matches_exact_text_and_uses_the_listed_speech_bounds(tmp_path):
    lines = []
    for i, text in enumerate(["Scroll down.", "Scroll up."]):
        sf.write(tmp_path / f"t{i}.wav", _speech(i), player.RATE, subtype="PCM_16")
        lines.append(json.dumps({"id": f"t{i}", "text": text, "start_s": 0.3, "end_s": 0.8}))
    audio, end_s = player.utterance(("Scroll down.", "Scroll up."), "\n".join(lines), tmp_path, gap_ms=150)
    assert end_s == pytest.approx(0.8 + 0.15 + 0.5)
    assert len(audio) / player.RATE == pytest.approx(end_s + 0.4)
    with pytest.raises(KeyError, match="scroll down"):
        player.utterance(("scroll down",), "\n".join(lines), tmp_path, gap_ms=150)


def test_utterance_goes_round_the_takes_of_a_sentence(tmp_path):
    lines = []
    for i, speech_end in enumerate((0.7, 0.8)):
        sf.write(tmp_path / f"t{i}.wav", _speech(i), player.RATE, subtype="PCM_16")
        lines.append(json.dumps({"id": f"t{i}", "text": "Scroll up.", "start_s": 0.3, "end_s": speech_end}))
    ends = [
        player.utterance(("Scroll up.",), "\n".join(lines), tmp_path, gap_ms=150, take=n)[1] for n in range(3)
    ]
    assert ends == [pytest.approx(0.7), pytest.approx(0.8), pytest.approx(0.7)]


def test_benchmark_audio_comes_from_the_recordings_in_the_data_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("DESKPILOT_DATA", str(tmp_path))
    folder = tmp_path / "user-voice"
    folder.mkdir()
    sf.write(folder / "up-1.wav", _speech(0), player.RATE, subtype="PCM_16")
    take = {"id": "up-1", "text": "Scroll up.", "start_s": 0.3, "end_s": 0.8, "peak_end_s": 1.4}
    (folder / "clips.jsonl").write_text(json.dumps(take))
    assert player.benchmark_utterance(("Scroll up.",), gap_ms=400)[1] == pytest.approx(0.8)
