"""Does the model pick the right target from the element list alone, or does it need the picture?

    uv run python -m bench.probe_look --check    # render the pages, check the expected targets, no calls
    uv run python -m bench.probe_look --live     # 16 live calls: 8 first steps, with and without the picture
    uv run python -m bench.probe_look --report   # score the saved answers again

The pages are the first screens of eight benchmark tasks (the three that change during the call start from
the same screen as the ones they copy). Every case is asked twice with the same element list: once with the
screenshot and once without. The expected answers are below, written before any call; scoring is by rule.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import httpx
import numpy as np
from PIL import Image

from bench.probe import seconds
from bench.probe_pick import _js, headless
from bench.scenes import tasks
from bench.scenes.server import _CSS
from deskpilot.infer.client import ModelClient, ModelError, data_dir
from deskpilot.infer.ledger import BudgetExceeded, Ledger
from deskpilot.infer.parser import Parsed, parse_line
from deskpilot.infer.prompt import build_request
from deskpilot.observe.elements_cdp import SCRIPT
from deskpilot.observe.gate import encode_jpeg
from deskpilot.state import IMAGE_SIZE, Element, FrameRef, Rect, Request, Snapshot

PURPOSE = "look-check"
MAX_CALLS = 24  # the most this check may spend; the ledger's own cap of 90 stays in force
ARMS = ("text", "picture")


@dataclass(frozen=True)
class Case:
    id: str  # also the benchmark task it was taken from
    seed: int
    verb: str  # the verb the first command must have
    key: str | None  # data-k of the element it must name; None for a scroll
    direction: str | None = None


CASES = (
    Case("first-result", 101, "click", "result-1"),
    Case("dismiss", 102, "click", "close"),
    Case("scroll-down", 103, "scroll", None, "down"),
    Case("link", 104, "click", "the-link"),
    Case("moved", 105, "click", "result-1"),
    Case("vanished", 106, "click", "the-link"),
    Case("covered", 107, "click", "result-1"),
    Case("flights", 108, "type", "query"),
)


@dataclass(frozen=True)
class Page:
    jpeg: bytes
    elements: tuple[Element, ...]
    keys: dict[str, str | None]  # element id -> data-k


def instruction(case: Case) -> str:
    return tasks.TASKS[case.id].utterances[0]


async def render() -> dict[str, Page]:
    pages = {}
    width, height = IMAGE_SIZE
    async with headless() as tab:
        await tab.call(
            "Emulation.setDeviceMetricsOverride",
            width=width,
            height=height,
            deviceScaleFactor=1,
            mobile=False,
        )
        for case in CASES:
            body = tasks.TASKS[case.id].render(tasks._rng(case.id, case.seed))
            html = f"<!doctype html><meta charset=utf-8><title>Demo page</title><style>{_CSS}</style>{body}"
            await tab.call("Page.navigate", url="data:text/html;charset=utf-8," + quote(html))
            for _ in range(100):
                if await _js(tab, "document.readyState === 'complete' && document.title === 'Demo page'"):
                    break
                await asyncio.sleep(0.02)
            await _js(tab, SCRIPT)
            elements, keys = [], {}
            for raw in (await _js(tab, "dp.list()"))["elements"]:
                x, y, w, h = (round(v) for v in raw["rect"])
                ident = f"e{len(elements) + 1}"
                keys[ident] = await _js(
                    tab, f"document.elementFromPoint({x + w / 2},{y + h / 2})?.closest('[data-k]')?.dataset.k"
                )
                elements.append(
                    Element(
                        ident,
                        f"cdp|{raw['role']}|{raw['name']}|{raw['n']}",
                        "cdp",
                        raw["role"],
                        raw["name"],
                        Rect(x, y, w, h),
                        raw["status"] != "disabled",
                        raw["editable"],
                        "Demo page",
                    )
                )
            shot = (await tab.call("Page.captureScreenshot", format="png"))["data"]
            image = Image.open(io.BytesIO(base64.b64decode(shot))).convert("RGB")
            if image.size != IMAGE_SIZE:
                raise RuntimeError(f"screenshot is {image.size}, not {IMAGE_SIZE}")
            bgrx = np.dstack([np.asarray(image)[:, :, ::-1], np.zeros((height, width), np.uint8)])
            pages[case.id] = Page(encode_jpeg(np.ascontiguousarray(bgrx)), tuple(elements), keys)
    return pages


def check(pages: dict[str, Page]) -> list[str]:
    """Problems with the cases themselves; every expected element must be listed exactly once."""
    problems = []
    for case in CASES:
        page = pages[case.id]
        listed = list(page.keys.values()).count(case.key)
        if case.key and listed != 1:
            problems.append(f"{case.id}: {case.key} is listed {listed} times")
    return problems


def request(arm: str, case: Case, page: Page) -> Request:
    frame = FrameRef(*IMAGE_SIZE, None, lambda _: page.jpeg)
    snapshot = Snapshot(1, 0, frame, page.elements, "Demo page", "browser", True, sendable=True)
    image = page.jpeg if arm == "picture" else None
    req = build_request(snapshot, instruction(case), (), image, scene=f"look-{arm}-{case.id}")
    return Request(**{**req.__dict__, "purpose": f"{PURPOSE}-{arm}", "max_tokens": 60})


def score(case: Case, page: Page, answer: str) -> dict[str, bool]:
    """`hit`: the first command is the one expected. `look`: the model asked for the picture instead."""
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    first = parse_line(lines[0]) if lines else None
    if not isinstance(first, Parsed):
        return {"hit": False, "look": False}
    if first.verb == "look":
        return {"hit": False, "look": True}
    if first.verb != case.verb:
        return {"hit": False, "look": False}
    if case.verb == "scroll":
        return {"hit": first.args[0] == case.direction, "look": False}
    return {"hit": page.keys.get(first.target or "") == case.key, "look": False}


def jobs() -> list[tuple[str, Case]]:
    return [(arm, case) for case in CASES for arm in ARMS]  # the two arms side by side: drift hits both


def report(pages: dict[str, Page], answers: dict, ttft: dict) -> str:
    lines = [f"answered {len(answers)}/{len(jobs())}"]
    for arm in ARMS:
        done = [(c, answers[f"{arm}/{c.id}"]) for c in CASES if f"{arm}/{c.id}" in answers]
        scores = [score(c, pages[c.id], a) for c, a in done]
        first = [ttft[f"{arm}/{c.id}"] for c, _ in done if ttft.get(f"{arm}/{c.id}")]
        hits, looks = sum(s["hit"] for s in scores), sum(s["look"] for s in scores)
        p50 = f"first token p50 {statistics.median(first):.0f} ms (n={len(first)})" if first else "no timings"
        lines.append(f"{arm}: right target {hits}/{len(done)}, asked to look {looks}; {p50}")
        lines += [
            f"  miss {arm}/{c.id}: {a!r}" for (c, a), s in zip(done, scores, strict=True) if not s["hit"]
        ]
    return "\n".join(lines)


def saved(out: Path) -> tuple[dict, dict]:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "answers.json"
    data = json.loads(path.read_text()) if path.exists() else {"answers": {}, "ttft": {}}
    return data["answers"], data["ttft"]


async def run_live(pages: dict[str, Page], out: Path) -> tuple[dict, dict]:
    """One call per job, saved as it arrives; a rerun asks only what is still missing."""
    answers, ttft = saved(out)
    todo = [(a, c) for a, c in jobs() if f"{a}/{c.id}" not in answers]
    ledger = Ledger(data_dir() / "api-ledger.jsonl")
    if len(todo) > MAX_CALLS:
        raise SystemExit(f"{len(todo)} calls wanted, {MAX_CALLS} allowed")
    used = ledger.used_today()
    print(f"{used} calls in the last 24 h; {len(todo)} to make", flush=True)
    client = ModelClient(ledger=ledger, record_dir=out)
    failed = 0
    try:
        await client.connect()
        for arm, case in todo:
            key = f"{arm}/{case.id}"
            try:
                answer = "".join([t async for t in client.stream(request(arm, case, pages[case.id]))])
            except (BudgetExceeded, ModelError, httpx.HTTPError) as e:
                failed += 1
                print(f"{key} ERROR {str(e)[:300]}", flush=True)
                if failed == 2:
                    print("two calls in a row failed: stopping", flush=True)
                    break
                await asyncio.sleep(getattr(e, "retry_after_s", None) or 60)
                continue  # left out; the next run asks it again
            failed = 0
            stats = client.last_stats
            answers[key] = answer
            ttft[key] = round(stats.first_token_ns / 1e6, 1) if stats.first_token_ns else None
            (out / "answers.json").write_text(json.dumps({"answers": answers, "ttft": ttft}, indent=1))
            print(f"{key} {answer!r} first token {ttft[key]} ms", flush=True)
            reset = seconds(stats.ratelimit.get("x-ratelimit-reset-tokens", ""))
            await asyncio.sleep((reset or 20) + 1 if arm == "picture" else 7)
    finally:
        await client.aclose()
    return answers, ttft


async def run(args: argparse.Namespace) -> None:
    out = data_dir() / "fixtures" / "look"
    pages = await render()
    if problems := check(pages):
        raise SystemExit("\n".join(problems))
    if args.check:
        print(f"{len(CASES)} cases ok; list sizes:", {c.id: len(pages[c.id].elements) for c in CASES})
        return
    answers, ttft = await run_live(pages, out) if args.live else saved(out)
    print(report(pages, answers, ttft))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("check", "live", "report"):
        mode.add_argument(f"--{name}", action="store_true")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
