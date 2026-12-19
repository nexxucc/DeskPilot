"""Convert page timestamps (ms, performance.timeOrigin + performance.now()) to time.monotonic_ns()."""

import time
from collections.abc import Awaitable, Callable

MAX_DRIFT_NS = 2_000_000
PAGE_CLOCK_JS = "performance.timeOrigin + performance.now()"


def sample_offset(page_now_ms: Callable[[], float], samples: int = 15) -> int:
    """monotonic_ns - page_ns, taken from the sample with the shortest round trip."""
    best: tuple[int, int] | None = None
    for _ in range(samples):
        t0 = time.monotonic_ns()
        page_ms = page_now_ms()
        t1 = time.monotonic_ns()
        if best is None or t1 - t0 < best[0]:
            best = (t1 - t0, (t0 + t1) // 2 - round(page_ms * 1e6))
    assert best is not None
    return best[1]


async def sample_offset_async(page_now_ms: Callable[[], Awaitable[float]], samples: int = 15) -> int:
    """`sample_offset` for a page that is asked from the event loop."""
    best: tuple[int, int] | None = None
    for _ in range(samples):
        t0 = time.monotonic_ns()
        page_ms = await page_now_ms()
        t1 = time.monotonic_ns()
        if best is None or t1 - t0 < best[0]:
            best = (t1 - t0, (t0 + t1) // 2 - round(page_ms * 1e6))
    assert best is not None
    return best[1]


def to_monotonic_ns(page_ms: float, offset_start: int, offset_end: int) -> int:
    """Raises if the offsets taken at the start and end of a run disagree: the run must be discarded."""
    if abs(offset_end - offset_start) > MAX_DRIFT_NS:
        raise ValueError(f"page clock drifted {abs(offset_end - offset_start) / 1e6:.1f} ms during the run")
    return round(page_ms * 1e6) + (offset_start + offset_end) // 2
