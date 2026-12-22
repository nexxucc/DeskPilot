"""Turn run directories into tables. Live and replayed runs are reported separately, never pooled.

python -m bench.report RUN_DIR [RUN_DIR ...]

A directory that holds parts (part-a, part-b) stands for all of them; parts get sections of their own.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bench.runner import read_results
from bench.scenes import tasks
from deskpilot.trace import read_trace

SEGMENTS = (
    "speech end -> intent",
    "intent -> call_start",
    "call_start -> first_token",
    "first_token -> cmd_emitted",
    "cmd_emitted -> action",
    "action -> effect",
)


def load(run_dirs: list[str | Path]) -> list[dict]:
    """The latest row of every run, with its trace and planned count."""
    rows: list[dict] = []
    commits: dict[str, str] = {}
    directories = []
    for given in map(Path, run_dirs):
        parts = [] if (given / "manifest.json").exists() else sorted(given.glob("part-*"))
        directories += parts or [given]
    for directory in directories:
        manifest = json.loads((directory / "manifest.json").read_text())
        mode, commit = manifest["mode"], manifest["commit"]
        if commits.setdefault(mode, commit) != commit:
            raise ValueError(
                f"{mode} runs from different commits ({commits[mode]}, {commit}) cannot be pooled"
            )
        attempts = read_results(directory)
        latest = {r["run_id"]: r for r in attempts}
        discards = Counter(r["run_id"] for r in attempts if r["status"] == "discarded")
        for row in latest.values():
            row["discards"] = discards[row["run_id"]]
            row["trace"] = directory / "traces" / f"{row['run_id']}.jsonl"
            row["planned"] = len(manifest["tasks"]) * manifest["repeats"]
            row["dir"] = str(directory)
            row["gap_ms"] = manifest.get("gap_ms", tasks.JOIN_GAP_MS)
            row["stand_in"] = manifest.get("settings", {}).get("stand_in", False)
            row["part"] = manifest.get("settings", {}).get("part", "")
            row["image"] = manifest.get("settings", {}).get("image", {}).get(row["system"], "")
            rows.append(row)
    return rows


def bootstrap(values: list[float], stat, resamples: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(estimate, low, high): the statistic and its 95% percentile bootstrap interval."""
    data = np.asarray(values, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(data), (resamples, len(data)))
    low, high = np.percentile(stat(data[picks], axis=1), [2.5, 97.5])
    return float(stat(data)), float(low), float(high)


def _p95(a, axis=None):
    return np.percentile(a, 95, axis=axis)


def _ms(values: list[float], stat) -> str:
    if not values:
        return "-"
    estimate, low, high = bootstrap(values, stat)
    return f"{estimate:.0f} [{low:.0f}, {high:.0f}]"


def _rate(flags: list[bool]) -> str:
    estimate, low, high = bootstrap(flags, np.mean)
    return f"{estimate:.0%} [{low:.0%}, {high:.0%}]"


def _success(group: list[dict]) -> str:
    return _rate([r["outcome"] == "success" for r in group])


def server_queue(groups: dict[tuple[str, str], list[dict]]) -> list[list[str]]:
    """Per system: the server's queue over all calls, and p50 as measured beside p50 without it."""
    rows = []
    for (series, first), group in sorted(groups.items()):
        queued = [ms for r in group for ms in r.get("queue_ms") or ()]
        if first != "all" or not queued:
            continue
        timed = [r for r in group if r["outcome"] == "success" and r.get("latency_no_queue_ms") is not None]
        rows.append(
            [
                series,
                f"{len(queued)}/{sum(r.get('calls', 0) for r in group)}",
                f"{np.median(queued):.0f}",
                f"{max(queued):.0f}",
                str(len(timed)),
                _ms([r["latency_ms"] for r in timed], np.median),
                _ms([r["latency_no_queue_ms"] for r in timed], np.median),
            ]
        )
    return rows


def segments(trace: list[dict]) -> dict[str, float] | None:
    """Stage times in ms for the first correct command, or None if the trace does not show every stage."""
    t = {e["ev"]: e["t_ns"] for e in trace if e["ev"] == "speech_end_truth"}
    effect = next((e for e in trace if e["ev"] == "effect" and e.get("correct")), None)
    if "speech_end_truth" not in t or effect is None:
        return None

    def last(ev: str, before: int, gen=None) -> dict | None:
        found = [
            e for e in trace if e["ev"] == ev and e["t_ns"] <= before and (gen is None or e.get("gen") == gen)
        ]
        return found[-1] if found else None

    action = last("action", effect["t_ns"])
    command = action and last("cmd_emitted", action["t_ns"], action.get("gen"))
    if not command:
        return None
    start = last("call_start", command["t_ns"], command.get("gen"))
    token = last("first_token", command["t_ns"], command.get("gen"))
    intent = start and last("intent", start["t_ns"])
    if not (start and token and intent):
        return None
    times = [t["speech_end_truth"]] + [e["t_ns"] for e in (intent, start, token, command, action, effect)]
    return {name: (b - a) / 1e6 for name, a, b in zip(SEGMENTS, times[:-1], times[1:], strict=True)}


def call_stages(trace: list[dict]) -> list[tuple[str, float]]:
    """(mode, time to first token in ms) of every call that got one."""
    tokens = {e.get("gen"): e["t_ns"] for e in trace if e["ev"] == "first_token"}
    return [
        (e.get("mode", "?"), (tokens[e.get("gen")] - e["t_ns"]) / 1e6)
        for e in trace
        if e["ev"] == "call_start" and e.get("gen") in tokens
    ]


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def per_task(rows: list[dict]) -> str:
    """Success, wrong and extra counts for each task and system; only for runs that name a picture rule."""
    ok = [r for r in rows if r["status"] == "ok" and r.get("image")]
    if not ok:
        return ""
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in ok:
        cells[r["task"], r["system"]].append(r)
    table = []
    for (task, system), group in sorted(cells.items()):
        won = sum(r["outcome"] == "success" for r in group)
        wrong = sum(r.get("wrong", 0) > 0 for r in group)
        extra = sum(r.get("extra", 0) > 0 for r in group)
        table.append(
            [task, f"{system} ({group[0]['image']})", str(len(group)), str(won), str(wrong), str(extra)]
        )
    return _table(["task", "system (picture rule)", "runs", "success", "with wrong", "with extra"], table)


def report(rows: list[dict]) -> str:
    out = []
    if any(r.get("stand_in") for r in rows):
        out.append("**STAND-IN MODEL: a wiring check. No number here says anything about a system.**")

    # the second sentence-gap case is a different condition: its own section, never pooled
    def case(r: dict) -> tuple[bool, str, int]:
        return r["mode"] != "live", r.get("part", ""), r.get("gap_ms", tasks.JOIN_GAP_MS)

    for replayed, part, gap_ms in sorted({case(r) for r in rows}):
        mode = "replay" if replayed else "live"
        of_mode = [r for r in rows if case(r) == (replayed, part, gap_ms)]
        label = "Live runs" if mode == "live" else "Replayed model timing"
        if part:
            label += f", part {part} ({', '.join(sorted({r['task'] for r in of_mode}))})"
        if gap_ms != tasks.JOIN_GAP_MS:
            label += f", {gap_ms} ms between sentences"
        groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        excluded: dict[str, int] = defaultdict(int)
        planned: dict[str, dict[str, int]] = defaultdict(dict)
        for row in of_mode:
            planned[row["system"]][row["dir"]] = row["planned"]
            if row["status"] != "ok":
                excluded[f"{row['system']} {row['status']}"] += 1
                continue
            series = row["system"] + (" (reflex)" if row.get("reflex") else "")
            groups[series, "all"].append(row)
            groups[series, row.get("first_call_mode") or "no call"].append(row)

        summary = []
        for (series, first), group in sorted(groups.items()):
            latency = [
                r["latency_ms"] for r in group if r["outcome"] == "success" and r["latency_ms"] is not None
            ]
            system = series.removesuffix(" (reflex)")
            done = f"{len(group)}/{sum(planned[system].values())}" if first == "all" else str(len(group))
            judged = [r["cut_short"] for r in group if r.get("cut_short") is not None]
            summary.append(
                [
                    series,
                    first,
                    done,
                    _rate([r.get("wrong", 0) > 0 for r in group]),
                    _rate([r.get("extra", 0) > 0 for r in group]),
                    _rate(judged) if judged else "-",
                    str(len(latency)),
                    _success(group),
                    _ms(latency, np.median),
                    _ms(latency, _p95),
                ]
            )
        header = [
            "system",
            "first call",
            "runs",
            "runs with a wrong action",
            "runs with an extra action",
            "acted on part of a sentence",
            "timed",
            "success",
            "p50 ms",
            "p95 ms",
        ]
        out.append(
            f"## {label}\n\nBrackets are 95% bootstrap intervals. Latency is speech end to the first "
            "correct effect, over successful runs only, so read it with the success rate. An extra action is "
            "one made after the goal was already met; it is counted apart from wrong actions and does not "
            "change success. A single latency "
            "is good to about +-20 ms (spread of the speech-end timestamp). "
            "Each sentence has up to five recorded takes; repeats beyond that add timing samples only, not "
            "new speech."
            "\n\n" + _table(header, summary)
        )
        thrown = Counter()
        for row in of_mode:
            thrown[row["system"]] += row.get("discards", 0)
        if +thrown:
            counts = ", ".join(f"{system} {n}" for system, n in sorted((+thrown).items()))
            out.append(f"Discarded attempts (harness or rate limit, done again): {counts}")
        if excluded:
            out.append("Excluded runs: " + ", ".join(f"{n} {k}" for k, n in sorted(excluded.items())))

        if desktop := per_task(of_mode):
            out.append(
                "Per task (desktop truth read from the app; success, wrong and extra actions are counts of "
                "runs). The picture rule is part of each system.\n\n" + desktop
            )

        if queued := server_queue(groups):
            header = [
                "system",
                "calls with a queue time",
                "queue median ms",
                "queue max ms",
                "timed",
                "p50 ms as measured",
                "p50 ms, server queue subtracted",
            ]
            out.append(
                "Time the model server held each call in its queue. The latency above and in the first p50 "
                "column is as measured and is the result; the last column is for reading only. It takes "
                "out the queueing that fell between the end of speech and the effect.\n\n"
                + _table(header, queued)
            )

        stages, calls = [], []
        for (series, first), group in sorted(groups.items()):
            if first != "all":
                continue
            traces = [read_trace(r["trace"]) for r in group if r["trace"].exists()]
            good = [
                read_trace(r["trace"]) for r in group if r["outcome"] == "success" and r["trace"].exists()
            ]
            split = [s for trace in good if (s := segments(trace))]
            if split:
                medians = [f"{np.median([s[name] for s in split]):.0f}" for name in SEGMENTS]
                stages.append([series, str(len(split)), _success(group), *medians])
            by_mode: dict[str, list[float]] = defaultdict(list)
            for trace in traces:
                for call_mode, ttft in call_stages(trace):
                    by_mode[call_mode].append(ttft)
            for call_mode, values in sorted(by_mode.items()):
                timing = [_ms(values, np.median), _ms(values, _p95)]
                calls.append([series, call_mode, str(len(values)), _success(group), *timing])
        if stages:
            header = ["system", "n", "success", *SEGMENTS]
            out.append("Median ms per stage, successful runs:\n\n" + _table(header, stages))
        if calls:
            header = ["system", "call mode", "calls", "run success", "first token p50 ms", "p95 ms"]
            out.append("Per model call:\n\n" + _table(header, calls))
    return "\n\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path)
    print(report(load(parser.parse_args().run_dirs)), end="")


if __name__ == "__main__":
    main()
