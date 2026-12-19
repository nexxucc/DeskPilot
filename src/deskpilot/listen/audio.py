"""Microphone audio through PipeWire, from a named source or the default one."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator

import numpy as np

RATE = 16000
BLOCK = 512  # samples, 32 ms: what the voice detector takes
_STRICT = "{ node.dont-fallback = true node.dont-reconnect = true node.dont-move = true }"


def source_exists(name: str) -> bool:
    dump = subprocess.run(["pw-dump"], capture_output=True, check=True, timeout=10).stdout
    return any((o.get("info") or {}).get("props", {}).get("node.name") == name for o in json.loads(dump))


def blocks(source: str | None = None) -> Iterator[np.ndarray]:
    """Blocks of float samples as they are recorded. A named source must exist: PipeWire would
    otherwise record from the default microphone without saying so."""
    if source and not source_exists(source):
        raise RuntimeError(f"no audio source named {source}")
    command = [
        "stdbuf", "-o0",  # unbuffered, or the recording arrives in bursts
        "pw-record", "--raw", f"--rate={RATE}", "--channels=1", "--format=s16", "--latency=20ms",
    ]  # fmt: skip
    if source:
        command += [f"--target={source}", f"--properties={_STRICT}"]
    with subprocess.Popen([*command, "-"], stdout=subprocess.PIPE) as recorder:
        try:
            while len(data := recorder.stdout.read(BLOCK * 2)) == BLOCK * 2:
                yield np.frombuffer(data, np.int16).astype(np.float32) / 32768
            raise RuntimeError("audio recording ended")
        finally:
            recorder.terminate()
