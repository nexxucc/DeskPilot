"""Scoring of one desktop run from the series of states the checker read while it went on.

A state is whatever the app shows that the task is about (a display, a folder, a cell, a command line,
the active window). The checker polls it; nothing here knows which app it came from.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

State = str | None  # None: the checker could not read it at that moment


@dataclass(frozen=True)
class Verdict:
    outcome: str  # success | fail | nothing
    correct_t_ns: int | None  # when the goal state was reached and stayed
    wrong: int  # changes into a state that is neither the start, an allowed step nor the goal
    extra: int  # changes after the goal state was first reached
    states: tuple[str, ...]  # the distinct readings in order, for the record


def judge(
    series: Sequence[tuple[int, State]],
    start: State,
    goal: str,
    step_ok: Callable[[str], bool] = lambda s: False,
) -> Verdict:
    """`series` is (t_ns, state) in time order. Unreadable moments are skipped, not counted.

    Success = the last reading is the goal; its time is the first reading of the final run of goal
    readings. Wrong = a change into a state that is not `start`, not the goal and not `step_ok` (a
    legitimate step on the way, such as half a typed number). Extra = changes after the goal was first met.
    """
    seen = [(t, s) for t, s in series if s is not None]
    changes = []
    previous = start
    for t, s in seen:
        if s != previous:
            changes.append((t, s))
        previous = s
    wrong = sum(1 for _, s in changes if s not in (start, goal) and not step_ok(s))
    first_goal = next((t for t, s in seen if s == goal), None)
    extra = 0 if first_goal is None else sum(1 for t, _ in changes if t > first_goal)
    reached = None
    for t, s in seen:
        reached = (reached or t) if s == goal else None
    done = bool(seen) and seen[-1][1] == goal
    outcome = "success" if done else ("fail" if changes else "nothing")
    return Verdict(outcome, reached if done else None, wrong, extra, tuple(dict.fromkeys(s for _, s in seen)))
