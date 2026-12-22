"""The desktop matrix: which runs, in which order, at what cost. Fixed before any live run.

    python -m bench.desktop.matrix --plan      what the live plan is and what it costs, nothing is run

The runs themselves go through `bench.runner.run_matrix` with `bench.desktop.execute.DesktopRun`, so
resume, discards, the rate-limit wait and the manifest check are the same as for the browser matrix.
Each system carries its picture rule, written into the manifest and shown in the report: the baselines
get the one of `infer/prompt.py` (B0 always sends a picture), ours is shown with `when_needed` and,
as a system of its own, with `always`.
"""

import argparse

from bench import baseline, runner
from bench.desktop.tasks import TASKS

OURS, OURS_ALWAYS = "ours", "ours-always"
IMAGE = {
    OURS: "when_needed",
    OURS_ALWAYS: "always",
    "B0": "always",
    "B1": "when_needed",
    "B1-fast": "when_needed",
}
LIVE_SYSTEMS = (OURS, "B0", "B1")  # ours-always and B1-fast run in the replay ablation only
CALL_LIMIT = 90  # of 100 a day
SPARE = 0.2  # share of the limit kept for runs that have to be done again
# Expected model calls of one run: most tasks are one action, typing and cell entry may take a second call.
CALLS = {"calc-times": 2.0, "calc-covered": 2.0, "calc-cell": 1.5, "kitty-type": 1.5}
DEFAULT_CALLS = 1.25
# part, tasks, systems, takes: the plan of the live day, in this order
PLAN = (("A", tuple(TASKS), LIVE_SYSTEMS, 2),)


def cost(task: str) -> float:
    return CALLS.get(task, DEFAULT_CALLS)


def settings(part: str, systems: tuple[str, ...]) -> dict:
    return {"desktop": True, "part": part, "image": {s: IMAGE[s] for s in systems}, "stand_in": False}


def matrices(mode: str, commit: str, seed: int = 1) -> list[tuple[str, runner.Matrix]]:
    """One matrix for each part of the plan: (part, matrix)."""
    return [
        (part, runner.Matrix(mode, systems, named, takes, seed, commit, settings(part, systems)))
        for part, named, systems, takes in PLAN
    ]


def estimate(parts: list[tuple[str, runner.Matrix]]) -> tuple[int, float]:
    """(runs, expected calls)."""
    specs = [spec for _, matrix in parts for spec in runner.plan(matrix)]
    return len(specs), sum(cost(s.task) for s in specs)


def describe(parts: list[tuple[str, runner.Matrix]]) -> str:
    runs, calls = estimate(parts)
    usable = CALL_LIMIT * (1 - SPARE)
    lines = [f"{runs} runs, about {calls:.0f} model calls; the limit is {CALL_LIMIT}, {usable:.0f} planned"]
    for part, matrix in parts:
        n = len(runner.plan(matrix))
        lines.append(f"  part {part}: {n} runs, {', '.join(matrix.systems)}; tasks {', '.join(matrix.tasks)}")
    if calls > usable:
        lines.append("  OVER the planned share: cut a part before starting")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true", required=True)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    print(describe(matrices("live", "-", args.seed)))
    known = {s.name for s in baseline.SYSTEMS} | {OURS, OURS_ALWAYS}
    assert set(IMAGE) == known, "every system has a picture rule"


if __name__ == "__main__":
    main()
