"""Captions for a recorded run: what the agent heard and how long it took, drawn on the video afterwards.

    uv run python -m bench.desktop.captions RUN_FOLDER VIDEO OUT --start-ns N [--label TEXT]

`--start-ns` is `time.monotonic_ns()` read just before the recorder was started (same clock as the traces).
The captions come from the traces and results of the run, so nothing on screen is typed by hand.
"""

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

LABEL = "Recorded voice clips of the author, played into the agent live; real model (Groq)"
SHOW_AFTER_S = 3.0  # how long a caption stays after the effect


@dataclass(frozen=True)
class Caption:
    start_s: float
    end_s: float
    lines: tuple[str, ...]


def captions(folder: Path, start_ns: int) -> list[Caption]:
    """One caption per successful run: the heard text from the speech end, the time to the effect."""
    done = {}
    for line in (folder / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("status") == "ok" and row.get("latency_ms") is not None:
            done[row["run_id"]] = row
    out = []
    for run_id, row in sorted(done.items()):
        trace = folder / "traces" / f"{run_id}.jsonl"
        if not trace.exists():
            continue
        events = [json.loads(x) for x in trace.read_text().splitlines()]
        truth = next((e["t_ns"] for e in events if e["ev"] == "speech_end_truth"), None)
        heard = [e["text"] for e in events if e["ev"] == "intent" and e.get("text")]
        if truth is None or not heard:
            continue
        begin = (truth - start_ns) / 1e9
        end = begin + row["latency_ms"] / 1000 + SHOW_AFTER_S
        out.append(
            Caption(
                begin,
                end,
                (f"Heard: {heard[-1]}", f"{row['latency_ms'] / 1000:.1f} s after the end of speech"),
            )
        )
    return out


def _quote(text: str) -> str:
    return text.replace("\\", "\\\\").replace("'", "\u2019").replace(":", "\\:").replace("%", "\\%")


def filters(caps: list[Caption], label: str = LABEL) -> str:
    bar = "drawbox=x=0:y=0:w=iw:h=44:color=black@0.7:t=fill"
    parts = [bar, f"drawtext=text='{_quote(label)}':fontcolor=white:fontsize=26:x=16:y=8"]
    for c in caps:
        window = f"enable='between(t,{c.start_s:.2f},{c.end_s:.2f})'"
        for i, line in enumerate(c.lines):
            y = f"h-{150 - i * 60}"
            parts.append(
                f"drawtext=text='{_quote(line)}':fontcolor=white:fontsize=40:box=1:boxcolor=black@0.7:"
                f"boxborderw=10:x=(w-text_w)/2:y={y}:{window}"
            )
    return ",".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--start-ns", type=int, required=True)
    parser.add_argument("--label", default=LABEL)
    args = parser.parse_args()
    caps = captions(args.folder, args.start_ns)
    if not caps:
        raise SystemExit("no successful run with a heard text: nothing to caption")
    script = args.out.with_suffix(".filters")
    script.write_text(filters(caps, args.label))
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(args.video),
            "-/filter:v",
            str(script),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-c:a",
            "copy",
            str(args.out),
        ],
        check=True,
    )
    for c in caps:
        print(f"{c.start_s:6.1f}-{c.end_s:6.1f} s  {' | '.join(c.lines)}")


if __name__ == "__main__":
    main()
