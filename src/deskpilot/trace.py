"""Timestamped run events as JSON lines. `emit` only appends to a queue; a thread does the writing."""

import json
import threading
import time
from collections import deque
from pathlib import Path

EVENTS = frozenset(
    {
        "speech_end_truth",
        "harness_end",
        "watch",
        "task_failed",
        "speech_onset",
        "stt_partial",
        "intent",
        "frame",
        "settled",
        "warm_start",
        "warm_end",
        "call_start",
        "first_token",
        "cmd_emitted",
        "call_end",
        "guard",
        "action",
        "effect",
        "goal_failed",
        "stt_restart",
    }
)

_RESERVED = frozenset({"run"})


class Tracer:
    """Writes one run's events to `path` (appending). Safe to call from any thread."""

    def __init__(self, path: str | Path, run: str, flush_s: float = 0.2) -> None:
        self.run = run
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: deque[dict] = deque()
        self._file = self.path.open("a", encoding="utf-8")
        self._stop = threading.Event()
        self._write_lock = threading.Lock()
        self._flush_s = flush_s
        self._thread = threading.Thread(target=self._drain_loop, name="trace-writer", daemon=True)
        self._thread.start()

    def emit(self, ev: str, t_ns: int | None = None, **extra) -> None:
        """Record an event. `t_ns` is only for times measured elsewhere (clip end, page events)."""
        if ev not in EVENTS:
            raise ValueError(f"unknown trace event: {ev}")
        if _RESERVED & extra.keys():
            raise ValueError("'run' is set by the tracer")
        if self._stop.is_set():
            raise RuntimeError("tracer is closed")
        record = {"t_ns": time.monotonic_ns() if t_ns is None else t_ns, "ev": ev, "run": self.run}
        record.update((k, v) for k, v in extra.items() if v is not None)
        self._queue.append(record)

    def flush(self) -> None:
        with self._write_lock:
            while self._queue:
                record = self._queue.popleft()
                self._file.write(json.dumps(record, separators=(",", ":"), default=str) + "\n")
            self._file.flush()

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        self._thread.join()
        self.flush()
        self._file.close()

    def __enter__(self) -> "Tracer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _drain_loop(self) -> None:
        while not self._stop.wait(self._flush_s):
            self.flush()


def read_trace(path: str | Path) -> list[dict]:
    """Events of a trace file in time order."""
    with Path(path).open(encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]
    return sorted(events, key=lambda e: e["t_ns"])
