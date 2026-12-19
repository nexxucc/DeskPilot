"""Append-only record of live model calls, and the hard budget enforced from it.

The file is shared by every process on the machine, so checking and appending happen under one file lock.
"""

from __future__ import annotations

import fcntl
import json
import time
import uuid
from collections.abc import Callable
from pathlib import Path

DAY_S = 86_400.0
MINUTE_S = 60.0


class BudgetExceeded(RuntimeError):
    def __init__(self, reason: str, retry_after_s: float) -> None:
        super().__init__(f"live call refused: {reason}; retry in {retry_after_s:.0f} s")
        self.retry_after_s = retry_after_s


class Ledger:
    def __init__(
        self,
        path: Path,
        max_calls_day: int = 90,
        max_calls_minute: int = 10,
        max_tokens_minute: int = 8_000,
        max_tokens_day: int = 200_000,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.path = Path(path)
        self.max_calls_day = max_calls_day
        self.max_calls_minute = max_calls_minute
        self.max_tokens_minute = max_tokens_minute
        self.max_tokens_day = max_tokens_day
        self.clock = clock

    def reserve(self, purpose: str, est_tokens: int) -> str:
        """Record a call about to be made, or raise `BudgetExceeded`. Returns the call id."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            now = self.clock()
            self._check(self._calls(f, now), now, est_tokens)
            call_id = uuid.uuid4().hex[:12]
            self._write(f, event="start", id=call_id, t=now, purpose=purpose, est_tokens=est_tokens)
        return call_id

    def finish(self, call_id: str, **fields) -> None:
        with self.path.open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self._write(f, event="end", id=call_id, t=self.clock(), **fields)

    def used_today(self) -> int:
        if not self.path.exists():
            return 0
        with self.path.open() as f:
            return len(self._calls(f, self.clock()))

    @staticmethod
    def _write(f, **record) -> None:
        f.write(json.dumps(record) + "\n")
        f.flush()

    @staticmethod
    def _calls(f, now: float) -> list[tuple[float, int, int]]:
        """(start time, tokens used, tokens charged) of each call in the last 24 h, oldest first.

        The per-minute limiter charges more than the usage it reports, so the estimate made before
        the call stands as the charge unless the usage turns out higher.
        """
        calls: dict[str, list] = {}
        for line in f:
            r = json.loads(line)
            if r["event"] == "start":
                calls[r["id"]] = [r["t"], r["est_tokens"], r["est_tokens"]]
            elif r["id"] in calls and r.get("total_tokens") is not None:
                call = calls[r["id"]]
                call[1], call[2] = r["total_tokens"], max(call[2], r["total_tokens"])
        return sorted((t, used, charge) for t, used, charge in calls.values() if now - t < DAY_S)

    def _check(self, day: list[tuple[float, int, int]], now: float, est: int) -> None:
        minute = [c for c in day if now - c[0] < MINUTE_S]
        limits = (
            ("calls per 24 h", day, DAY_S, self.max_calls_day, lambda c: 1, 1),
            ("tokens per 24 h", day, DAY_S, self.max_tokens_day, lambda c: c[1], est),
            ("calls per minute", minute, MINUTE_S, self.max_calls_minute, lambda c: 1, 1),
        )
        for name, calls, window, limit, weight, new in limits:
            total = sum(weight(c) for c in calls) + new
            if total <= limit:
                continue
            wait = window
            for c in calls:  # wait until enough old calls leave the window
                total -= weight(c)
                if total <= limit:
                    wait = c[0] + window - now
                    break
            raise BudgetExceeded(f"over {limit} {name}", max(wait, 0.0) + 0.1)
        self._check_minute_tokens(day, now, est)

    def _check_minute_tokens(self, day: list[tuple[float, int, int]], now: float, est: int) -> None:
        """A bucket that refills continuously, as the server's does: not a sum over the last minute."""
        limit = self.max_tokens_minute
        rate = limit / MINUTE_S
        level, last = float(limit), None
        for t, _, charge in day:
            if last is not None:
                level = min(limit, level + (t - last) * rate)
            level, last = level - charge, t
        if last is not None:
            level = min(limit, level + (now - last) * rate)
        if est > level:
            raise BudgetExceeded(f"over {limit} tokens per minute", (est - level) / rate + 0.1)
