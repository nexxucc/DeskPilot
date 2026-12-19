"""Download the speech models into data/models. Each archive unpacks into its own new directory.

Run: ``uv run python bench/speech/fetch_models.py NAME...`` (no names: list them)
"""

from __future__ import annotations

import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODELS = Path(__file__).parents[2] / "data/models"
BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
ARCHIVES = {
    "zipformer-20m": "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17",
    "zipformer-kroko": "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06",
    "zipformer-0626": "sherpa-onnx-streaming-zipformer-en-2023-06-26",
    "nemo-fc-480ms": "sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-480ms-int8",
    "nemotron-160ms": "sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25",
    "moonshine-tiny": "sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27",
    "moonshine-base": "sherpa-onnx-moonshine-base-en-quantized-2026-02-27",
    "parakeet-v2": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
}


def fetch(name: str) -> str:
    target = MODELS / name
    if target.exists():
        return f"{name}: already there"
    part = MODELS / f"{name}.part"
    part.mkdir(parents=True)
    archive = part / "model.tar.bz2"
    urllib.request.urlretrieve(BASE + ARCHIVES[name] + ".tar.bz2", archive)
    with tarfile.open(archive) as tar:
        tar.extractall(part, filter="data")
    archive.unlink()
    part.rename(target)
    return f"{name}: done"


def main() -> None:
    names = sys.argv[1:]
    if not names:
        print(*ARCHIVES, sep="\n")
        return
    MODELS.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(fetch, names):
            print(line)
    vad = MODELS / "silero_vad.onnx"
    if not vad.exists():
        urllib.request.urlretrieve(BASE + "silero_vad.onnx", vad)


if __name__ == "__main__":
    main()
