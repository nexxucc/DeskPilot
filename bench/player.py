"""Play speech clips into a virtual microphone and record when the speech ended.

A `pw-loopback` process provides a sink (`<name>_in`) feeding a source (`<name>`); both vanish when it
exits and the default devices are not touched. The program under test records from the source. The player
records from the same source and finds the clip in that recording, so `speech_end_truth` is the time the
last speech sample was delivered to a recorder, not the time playback was requested.

Manual use: python -m bench.player clip.wav [more.wav ...]   (16 kHz mono wav)
"""

import argparse
import json
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from deskpilot.infer.client import data_dir
from deskpilot.trace import Tracer

RATE = 16_000
NAME = "deskpilot_mic"
LEAD_S = 0.2  # silence sent first, while the playback stream is being linked
# A stream that cannot reach its target must fail, never fall back to the real microphone or speakers.
_STRICT = "{ node.dont-fallback = true node.dont-reconnect = true node.dont-move = true }"
# Under load (speech models loading) 10 ms buffers lose and insert a few ms of audio: 4 of 10 plays damaged.
# 20 ms or more: 0 of 10. The recorder asks what the listener asks; its arrival times are the clip's clock.
_LATENCY = {"--playback": "100ms", "--record": "20ms"}
_CHUNK = RATE // 100 * 2  # 10 ms of 16-bit samples, in bytes


@dataclass(frozen=True)
class Played:
    clip_start_ns: int
    speech_end_ns: int
    match: float  # normalised correlation of the recording with the clip, 1.0 is identical


def speech_bounds(audio: np.ndarray, rate: int = RATE, floor_db: float = 30.0) -> tuple[float, float]:
    """Start and end, in seconds, of the part within `floor_db` of the loudest 20 ms frame."""
    frame = rate // 50
    n = audio.size // frame
    level = np.sqrt(np.mean(audio[: n * frame].astype(np.float64).reshape(n, frame) ** 2, axis=1))
    if n == 0 or level.max() <= 0:
        raise ValueError("clip is silent")
    loud = np.flatnonzero(level >= level.max() * 10 ** (-floor_db / 20))
    return float(loud[0] * frame / rate), float((loud[-1] + 1) * frame / rate)


def load_clip(path: str | Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="int16")
    if rate != RATE or audio.ndim != 1:
        raise ValueError(f"{path}: need 16 kHz mono, got {rate} Hz, {audio.ndim} dimension(s)")
    return audio


def join(
    clips: list[np.ndarray], gap_ms: int, bounds: list[tuple[float, float]] | None = None
) -> tuple[np.ndarray, float]:
    """Clips with silence between their speech parts, and the end of the last speech in seconds.

    `bounds` are the (start, end) of speech in each clip, in seconds; measured here if not given.
    """
    bounds = bounds or [speech_bounds(clip) for clip in clips]
    gap = np.zeros(RATE * gap_ms // 1000, dtype=np.int16)
    parts: list[np.ndarray] = []
    for i, (clip, (start, end)) in enumerate(zip(clips, bounds, strict=True)):
        first = 0 if i == 0 else round(start * RATE)
        last = len(clip) if i == len(clips) - 1 else round(end * RATE)
        parts += [gap, clip[first:last]] if i else [clip[first:last]]
    audio = np.concatenate(parts)
    tail = len(clips[-1]) - round(bounds[-1][1] * RATE)
    return audio, (len(audio) - tail) / RATE


def utterance(
    texts: tuple[str, ...], clip_list: str, wav_dir: str | Path, gap_ms: int, take: int = 0
) -> tuple[np.ndarray, float]:
    """Audio and end of speech for the sentences of a task.

    `clip_list` is the JSON lines of the selected takes (id, text, start_s, end_s); sentences are matched on
    exact text and the audio is `wav_dir/<id>.wav`. A sentence may have several takes; `take` (the repeat
    number) goes round them.
    """
    takes: dict[str, list[dict]] = {}
    for line in clip_list.splitlines():
        if line.strip():
            entry = json.loads(line)
            takes.setdefault(entry["text"], []).append(entry)
    missing = [t for t in texts if t not in takes]
    if missing:
        raise KeyError(f"no selected take for: {missing}")
    chosen = [takes[t][take % len(takes[t])] for t in texts]
    clips = [load_clip(Path(wav_dir) / f"{take['id']}.wav") for take in chosen]
    return join(clips, gap_ms, [(take["start_s"], take["end_s"]) for take in chosen])


def benchmark_utterance(texts: tuple[str, ...], gap_ms: int, take: int = 0) -> tuple[np.ndarray, float]:
    """`utterance` from the main clip list: our own recordings in the data folder, several takes a sentence.

    The list's start_s and end_s bound the speech. Its peak_* fields run late and are not used.
    """
    folder = data_dir() / "user-voice"
    return utterance(texts, (folder / "clips.jsonl").read_text(encoding="utf-8"), folder, gap_ms, take)


def find(recording: np.ndarray, clip: np.ndarray) -> tuple[int, float]:
    """Offset of `clip` in `recording` and the normalised correlation there."""
    if len(recording) < len(clip):
        return 0, 0.0
    a, b = recording.astype(np.float64), clip.astype(np.float64)
    size = 1 << (len(a) + len(b)).bit_length()
    corr = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)[: len(a) - len(b) + 1]
    energy = np.concatenate(([0.0], np.cumsum(a * a)))
    norm = np.sqrt((energy[len(b) :] - energy[: -len(b)]) * np.dot(b, b))
    score = np.divide(corr, norm, out=np.zeros_like(corr), where=norm > 0)
    best = int(np.argmax(score))
    return best, float(score[best])


class _Tap:
    """Records the virtual source and maps sample positions to time.monotonic_ns()."""

    def __init__(self, stream) -> None:
        self._stream = stream
        self._lock = threading.Lock()
        self._data = bytearray()
        self._marks: list[tuple[int, int]] = []  # (samples received, arrival time)
        threading.Thread(target=self._read, name="mic-tap", daemon=True).start()

    def _read(self) -> None:
        while chunk := self._stream.read(_CHUNK):
            now = time.monotonic_ns()
            with self._lock:
                self._data += chunk
                self._marks.append((len(self._data) // 2, now))

    def length(self) -> int:
        with self._lock:
            return len(self._data) // 2

    def since(self, start: int) -> np.ndarray:
        with self._lock:
            return np.frombuffer(bytes(self._data[start * 2 : len(self._data) // 2 * 2]), dtype=np.int16)

    def time_of(self, sample: int) -> int:
        """Arrival time of a sample. Blocks only arrive late, never early, so the earliest estimate
        among nearby blocks is the best one. Nearby, because the audio and system clocks drift apart."""
        with self._lock:
            return min(
                t - (n - sample) * 1_000_000_000 // RATE
                for n, t in self._marks
                if abs(n - sample) <= RATE // 2
            )


class VirtualMic:
    def __init__(self, name: str = NAME, tracer: Tracer | None = None) -> None:
        self.name = name
        self.sink = name + "_in"
        self.tracer = tracer
        self._procs: list[subprocess.Popen] = []

    def __enter__(self) -> "VirtualMic":
        if _node_exists(self.name):
            raise RuntimeError(f"a node called {self.name} already exists")
        try:
            self._spawn(
                "pw-loopback",
                "--channels=1",
                "--channel-map=[ MONO ]",
                f"--capture-props=media.class=Audio/Sink node.name={self.sink} priority.session=1",
                f"--playback-props=media.class=Audio/Source node.name={self.name} priority.session=1",
            )
            _wait_for(lambda: _node_exists(self.name) and _node_exists(self.sink), "virtual microphone")
            rec = self._spawn(*self._cat("--record", self.name), stdout=subprocess.PIPE)
            self._tap = _Tap(rec.stdout)
            _wait_for(lambda: self._tap.length() > 0, "audio from the virtual microphone")
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc) -> None:
        for proc in reversed(self._procs):
            proc.terminate()
        for proc in self._procs:
            proc.wait(timeout=5)
        self._procs.clear()

    def _cat(self, mode: str, target: str) -> list[str]:
        return [
            "stdbuf", "-o0",  # unbuffered, or the recording arrives in 128 ms bursts
            "pw-cat", mode, "--raw", f"--rate={RATE}", "--channels=1", "--format=s16",
            f"--latency={_LATENCY[mode]}", f"--target={target}", f"--properties={_STRICT}", "-",
        ]  # fmt: skip

    def _spawn(self, *cmd: str, **pipes) -> subprocess.Popen:
        pipes.setdefault("stdout", subprocess.DEVNULL)
        proc = subprocess.Popen(cmd, stderr=subprocess.DEVNULL, **pipes)
        self._procs.append(proc)
        return proc

    def play(self, clip: np.ndarray, speech_end_s: float | None = None, **trace) -> Played:
        """Play one utterance in real time and return when its speech ended. Blocks."""
        if speech_end_s is None:
            speech_end_s = speech_bounds(clip)[1]
        mark = self._tap.length()
        lead = np.zeros(int(LEAD_S * RATE), dtype=np.int16)
        proc = self._spawn(*self._cat("--playback", self.sink), stdin=subprocess.PIPE)
        try:
            proc.communicate(np.concatenate([lead, clip, lead]).tobytes(), timeout=len(clip) / RATE + 10)
        finally:
            proc.kill()
            proc.wait()
            self._procs.remove(proc)
        time.sleep(0.2)
        offset, match = find(self._tap.since(mark), clip)
        if match < 0.8:
            raise RuntimeError(f"clip not found in the virtual microphone recording (match {match:.2f})")
        start = mark + offset
        played = Played(
            self._tap.time_of(start), self._tap.time_of(start + round(speech_end_s * RATE)), match
        )
        if self.tracer:
            self.tracer.emit("speech_end_truth", t_ns=played.speech_end_ns, **trace)
        return played


def _node_exists(name: str) -> bool:
    out = subprocess.run(["pw-dump"], capture_output=True, check=True, timeout=10).stdout
    return any(
        o.get("info", {}).get("props", {}).get("node.name") == name
        for o in json.loads(out)
        if o.get("type") == "PipeWire:Interface:Node"
    )


def _wait_for(check, what: str, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not check():
        if time.monotonic() > deadline:
            raise RuntimeError(f"timed out waiting for {what}")
        time.sleep(0.05)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clips", nargs="+", type=Path)
    parser.add_argument("--gap-ms", type=int, default=150)
    args = parser.parse_args()
    audio, end_s = join([load_clip(p) for p in args.clips], args.gap_ms)
    with VirtualMic() as mic:
        played = mic.play(audio, end_s)
    print(f"match {played.match:.3f}, speech ran {(played.speech_end_ns - played.clip_start_ns) / 1e9:.3f} s")


if __name__ == "__main__":
    main()
