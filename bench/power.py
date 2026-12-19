"""The state of the machine, which decides how fast speech is decoded: power, CPU clock and decode time.

On battery the processor of the test laptop runs at about a third of its speed, and every time measured
with the recogniser in it grows with that.
"""

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from deskpilot.infer.client import data_dir

SUPPLIES = Path("/sys/class/power_supply")
CPUS = Path("/sys/devices/system/cpu")
CHECK_CLIP = "speech-clips/voice-commands/20261102T210443Z_t304nt.wav"  # public, 2 s
CHECK_S = 2.0  # decoding for less than this can fall wholly inside the processor's short boost
MAX_DRIFT = 0.25  # in decode time, between the first session of a matrix and a later one
ON_BATTERY = "the laptop is on battery: plug in the charger"


def _value(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def on_mains(supplies: Path = SUPPLIES) -> bool:
    """A machine that lists no mains adapter and no charger has no battery to run on."""
    found = [p for p in supplies.glob("*") if (p / "online").exists() and _value(p / "scope") != "Device"]
    adapters = [p for p in found if _value(p / "type") == "Mains"] or found
    return not adapters or any(_value(p / "online") == "1" for p in adapters)


def cpu_mhz(cpus: Path = CPUS) -> int | None:
    speeds = [int(v) for p in cpus.glob("cpu[0-9]*/cpufreq/scaling_cur_freq") if (v := _value(p))]
    return round(statistics.mean(speeds) / 1000) if speeds else None


@dataclass(frozen=True)
class State:
    mains: bool
    cpu_mhz: int | None
    decode_ms: int

    def fields(self) -> dict:
        power = "mains" if self.mains else "battery"
        return {"power": power, "cpu_mhz": self.cpu_mhz, "decode_ms": self.decode_ms}

    def describe(self) -> str:
        return ", ".join(f"{name} {value}" for name, value in self.fields().items())


@lru_cache(maxsize=1)
def _recogniser() -> tuple[Callable, object]:
    """The recogniser as the listener runs it, and the clip to time it on."""
    import soundfile as sf

    from deskpilot.listen.stt import Parakeet

    audio, _ = sf.read(data_dir() / CHECK_CLIP, dtype="float32")
    return Parakeet(), audio


def measure(decode: Callable | None = None, audio=None, check_s: float = CHECK_S) -> State:
    """Takes `check_s`, and longer the first time, when the model is loaded."""
    if decode is None:
        decode, audio = _recogniser()
    times, end = [], time.monotonic() + check_s
    while not times or time.monotonic() < end:
        began = time.monotonic()
        decode(audio)
        times.append((time.monotonic() - began) * 1000)
    # the clock is read straight after the work, before it has time to drop again
    return State(on_mains(), cpu_mhz(), round(statistics.median(times)))
