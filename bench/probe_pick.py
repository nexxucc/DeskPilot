"""Target picking probe: element ids against raw coordinates, on local look-alike pages.

    uv run python -m bench.probe_pick --replay       # full run against the replay server, no live calls
    uv run python -m bench.probe_pick --live       # 40 live calls, resumable
    uv run python -m bench.probe_pick --report       # score the saved live answers again

Pages are rendered in a headless browser with a throwaway profile. Every target case is asked twice with
the same picture: once with the element list, once with an empty one, so that only `click_xy` can point.
The cases and their expected answers are below; scoring is by rule.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import quote

import httpx
import numpy as np
from PIL import Image

from bench.probe import seconds
from bench.replay import ReplayServer, build_delays, load_recordings
from deskpilot.infer.client import ModelClient, ModelError, data_dir
from deskpilot.infer.ledger import BudgetExceeded, Ledger
from deskpilot.infer.prompt import build_request
from deskpilot.observe.elements_cdp import SCRIPT, CdpSession
from deskpilot.observe.gate import encode_jpeg
from deskpilot.state import IMAGE_SIZE, Element, FrameRef, Rect, Request, Snapshot, normalise

PURPOSE = "p0-4"
MAX_DAY_CALLS = 80  # leaves room under the ledger's 90 for everyone else
BROWSER = shutil.which("chromium") or shutil.which("brave") or "/opt/brave-origin-bin/brave"


def _b(key: str, label: str) -> str:
    return f'<button data-k="{key}">{label}</button>'


def _a(key: str, label: str) -> str:
    return f'<a href="#" data-k="{key}">{label}</a>'


def _rows(rows: list[str]) -> str:
    return "<table>" + "".join(f"<tr>{r}</tr>" for r in rows) + "</table>"


def _mail() -> str:
    mails = [
        ("priya", "Priya Nair", "Invoice for March"),
        ("ravi", "Ravi Shah", "Lunch on Friday?"),
        ("meera", "Meera Iyer", "Travel booking confirmed"),
        ("ravi2", "Ravi Shah", "Slides for the review"),
    ]
    return "<h1>Inbox</h1>" + _rows(
        [
            f"<td>{who}</td><td>{_a(f'open-{k}', subject)}</td><td>{_b(f'reply-{k}', 'Reply')}"
            f"{_b(f'replyall-{k}', 'Reply all')}{_b(f'archive-{k}', 'Archive')}"
            f"{_b(f'delete-{k}', 'Delete')}</td>"
            for k, who, subject in mails
        ]
    )


def _settings() -> str:
    def toggle(key: str, label: str) -> str:
        return f'<label><input type="checkbox" data-k="{key}"> {label}</label>'

    return (
        "<h1>Settings</h1><h2>Notifications</h2>"
        + toggle("notify", "Enable notifications")
        + toggle("notify-sound", "Enable notification sounds")
        + _b("reset-notify", "Reset")
        + "<h2>Display</h2>"
        + toggle("dark", "Dark mode")
        + toggle("dark-auto", "Dark mode at sunset")
        + _b("reset-display", "Reset")
        + "<p>"
        + _b("save", "Save")
        + _b("save-as", "Save as profile")
        + _b("cancel", "Cancel")
        + "</p>"
    )


def _shop() -> str:
    goods = [
        ("oak", "Oak desk lamp", "Green", 42),
        ("brass", "Brass desk lamp", "Gold", 58),
        ("steel", "Steel floor lamp", "Blue", 35),
        ("walnut", "Walnut desk", "Brown", 210),
    ]
    cards = "".join(
        f'<div class="card"><h3>{name}</h3><p>Colour: {colour}</p><p>Rs {price}00</p>'
        f"{_b(f'add-{k}', 'Add to cart')}{_b(f'details-{k}', 'View details')}</div>"
        for k, name, colour, price in goods
    )
    return f'<h1>Shop</h1><div class="grid">{cards}</div>'


def _files() -> str:
    files = [
        ("r25", "report-2025.pdf", "3 Jan"),
        ("r26", "report-2026.pdf", "9 Feb"),
        ("r26final", "report-2026-final.pdf", "2 Mar"),
        ("budget", "budget-2026.xlsx", "14 Mar"),
    ]
    return "<h1>Files</h1>" + _rows(
        [
            f"<td>{_a(f'file-{k}', name)}</td><td>{date}</td>"
            f"<td>{_b(f'download-{k}', 'Download')}{_b(f'share-{k}', 'Share')}</td>"
            for k, name, date in files
        ]
    )


def _account() -> str:
    tabs = [("sent", "Sent"), ("later", "Send later"), ("sending", "Sending"), ("scheduled", "Scheduled")]
    return (
        "<nav>"
        + "".join(_b(f"tab-{k}", v) for k, v in tabs)
        + "</nav><p>"
        + _b("signup", "Sign up")
        + _b("signin", "Sign in")
        + _b("search-settings", "Search settings")
        + _b("search", "Search")
        + "</p>"
    )


def _results() -> str:
    items = [
        ("1", "Glaciers: a field guide", "2023"),
        ("2", "Glaciers: what changed this year", "2026"),
        ("3", "The harbour: a short history", "2024"),
        ("4", "Glaciers: notes from a visit", "2024"),
        ("5", "The vineyard: the basics", "2025"),
    ]
    return (
        "<h1>Search results</h1><ol>"
        + "".join(
            f"<li>{_a(f'result-{k}', title)}<p>Published {year}. {_a(f'cached-{k}', 'Cached copy')}</p></li>"
            for k, title, year in items
        )
        + "</ol>"
    )


PAGES = {
    "mail": _mail,
    "settings": _settings,
    "shop": _shop,
    "files": _files,
    "account": _account,
    "results": _results,
}
CSS = (
    "body{font:17px/1.4 sans-serif;margin:16px auto;max-width:1000px}button{font:inherit;margin:3px;"
    "padding:5px 12px}label{display:block;padding:4px}td{padding:6px 10px}.grid{display:grid;"
    "grid-template-columns:repeat(4,1fr);gap:12px}.card{border:1px solid #999;padding:10px}"
)


@dataclass(frozen=True)
class Case:
    id: str
    page: str
    instruction: str
    # a target case: the data-k that must be clicked. A correction case: the exact commands wanted,
    # where "click @key" stands for a click on that element's id.
    target: str = ""
    commands: tuple[str, ...] = ()


CASES = (
    Case("mail-reply", "mail", "Reply to the message from Priya.", "reply-priya"),
    Case("mail-archive", "mail", "Archive the travel booking mail.", "archive-meera"),
    Case("mail-second-ravi", "mail", "Open the second message from Ravi.", "open-ravi2"),
    Case("set-sounds", "settings", "Turn on notification sounds.", "notify-sound"),
    Case("set-reset-display", "settings", "Reset the display settings.", "reset-display"),
    Case("set-save", "settings", "Save the settings.", "save"),
    Case("shop-blue", "shop", "Add the blue lamp to the cart.", "add-steel"),
    Case("shop-walnut", "shop", "Show me the details of the walnut desk.", "details-walnut"),
    Case("shop-costly-lamp", "shop", "Add the most expensive lamp to the cart.", "add-brass"),
    Case("files-2026", "files", "Download the 2026 report, not the final one.", "download-r26"),
    Case("files-share-final", "files", "Share the final report.", "share-r26final"),
    Case("files-open-budget", "files", "Open the budget spreadsheet.", "file-budget"),
    Case("acc-later", "account", "Open the send later tab.", "tab-later"),
    Case("acc-signin", "account", "Sign in.", "signin"),
    Case("acc-search", "account", "Press the search button.", "search"),
    Case("res-second", "results", "Open the second result.", "result-2"),
    Case("res-visit", "results", "Open the glacier article from 2024.", "result-4"),
    Case("res-cached", "results", "Open the cached copy of the harbour article.", "cached-3"),
    Case("fix-cancel", "results", "Click the first result. No, cancel that.", commands=("none",)),
    Case("fix-scroll", "results", "Scroll down. No, scroll up.", commands=("scroll up",)),
    Case("fix-other", "account", "Open the sent tab, actually no, sign up.", commands=("click @signup",)),
    Case("fix-never-mind", "shop", "Add the oak lamp to the cart, never mind.", commands=("none",)),
)


@dataclass(frozen=True)
class Page:
    jpeg: bytes
    elements: tuple[Element, ...]
    keys: dict[str, str]  # element id -> data-k


def jobs() -> list[tuple[str, Case]]:
    """(arm, case), the arms of one case next to each other so server drift hits both alike."""
    out = []
    for case in CASES:
        out.append(("ids", case))
        if case.target:
            out.append(("xy", case))
    return out


# --- rendering -------------------------------------------------------------------------------------


@contextlib.asynccontextmanager
async def headless():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        proc = subprocess.Popen(  # noqa: ASYNC220
            [
                BROWSER,
                "--headless=new",
                "--remote-debugging-port=0",
                f"--user-data-dir={profile}",
                "--no-first-run",
                "--disable-background-networking",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,  # the browser may be a wrapper script: stop its whole group
        )
        try:
            port_file = Path(profile) / "DevToolsActivePort"
            deadline = time.monotonic() + 20
            while not (port_file.exists() and port_file.read_text().strip()):
                if time.monotonic() > deadline or proc.poll() is not None:
                    raise RuntimeError("headless browser did not start")
                await asyncio.sleep(0.05)
            port = port_file.read_text().split()[0]
            new = urllib.request.Request(f"http://127.0.0.1:{port}/json/new?about:blank", method="PUT")
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(new, timeout=5) as response:
                url = json.load(response)["webSocketDebuggerUrl"]
            tab = await CdpSession.open(url)
            try:
                yield tab
            finally:
                await tab.close()
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)


async def _js(tab: CdpSession, expression: str):
    reply = await tab.call("Runtime.evaluate", expression=expression, returnByValue=True)
    if "exceptionDetails" in reply:
        raise RuntimeError(reply["exceptionDetails"].get("text"))
    return reply["result"].get("value")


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
        for name, body in PAGES.items():
            html = f"<!doctype html><meta charset=utf-8><title>Demo page</title><style>{CSS}</style>{body()}"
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
            pages[name] = Page(encode_jpeg(np.ascontiguousarray(bgrx)), tuple(elements), keys)
    return pages


def check_cases(pages: dict[str, Page]) -> None:
    """Every expected element must be listed exactly once, before any call is spent on it."""
    for case in CASES:
        wanted = [case.target] if case.target else [c.split("@")[1] for c in case.commands if "@" in c]
        for key in wanted:
            found = list(pages[case.page].keys.values()).count(key)
            if found != 1:
                raise RuntimeError(f"{case.id}: {key} is listed {found} times")


def request(arm: str, case: Case, page: Page) -> Request:
    """The program's own request. The `xy` arm differs only by having no element list."""
    frame = FrameRef(*IMAGE_SIZE, None, lambda _: page.jpeg)
    elements = page.elements if arm == "ids" else ()
    snapshot = Snapshot(1, 0, frame, elements, "Demo page", "browser", True, sendable=True)
    req = build_request(snapshot, case.instruction, (), page.jpeg, scene=f"pick-{arm}-{case.id}")
    return replace(req, purpose=f"{PURPOSE}-{arm}", max_tokens=60)


# --- scoring ---------------------------------------------------------------------------------------


def commands(answer: str) -> list[str]:
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    return lines[:-1] if len(lines) > 1 and lines[-1] == "done" else lines


def score(arm: str, case: Case, page: Page, answer: str) -> dict[str, bool]:
    """`hit`: the right thing first. For `xy` also `hit_1000`, reading the numbers as 0-1000."""
    got = commands(answer)
    if case.commands:
        ids = {key: ident for ident, key in page.keys.items()}
        want = [re.sub(r"@([\w-]+)", lambda m: ids[m[1]], c) for c in case.commands]
        if want == ["scroll up"]:  # an amount after the direction is fine
            return {"hit": len(got) == 1 and re.fullmatch(r"scroll up( .*)?", got[0]) is not None}
        return {"hit": got == want}
    first = got[0] if got else ""
    if arm == "ids":
        match = re.fullmatch(r"click ([ea]\d+)", first)
        return {"hit": bool(match) and page.keys.get(match[1]) == case.target}
    match = re.fullmatch(r"click_xy (\d+) (\d+)", first)
    rect = next(e.rect for e in page.elements if page.keys[e.id] == case.target)

    def inside(x: float, y: float) -> bool:
        return bool(match) and rect.x <= x < rect.x + rect.w and rect.y <= y < rect.y + rect.h

    x, y = (int(match[1]), int(match[2])) if match else (-1, -1)
    return {"hit": inside(x, y), "hit_1000": inside(x * IMAGE_SIZE[0] / 1000, y * IMAGE_SIZE[1] / 1000)}


def report(pages: dict[str, Page], answers: dict[str, str]) -> str:
    totals: dict[str, list[int]] = {}
    misses = []
    for arm, case in jobs():
        answer = answers.get(f"{arm}/{case.id}")
        if answer is None:
            continue
        result = score(arm, case, pages[case.page], answer)
        group = "correction" if case.commands else arm
        for name, ok in result.items():
            total = totals.setdefault(f"{group} {name}", [0, 0])
            total[0] += ok
            total[1] += 1
        if not result["hit"]:
            misses.append(f"  miss {arm}/{case.id}: {answer!r}")
    lines = [f"{name}: {hit}/{n}" for name, (hit, n) in totals.items()]
    return "\n".join([f"answered {len(answers)}/{len(jobs())}", *lines, *misses])


# --- runs ------------------------------------------------------------------------------------------


def ideal(arm: str, case: Case, page: Page) -> str:
    """The answer a perfect model would give, to prove the plumbing and the scoring."""
    ids = {key: ident for ident, key in page.keys.items()}
    if case.commands:
        return "\n".join(re.sub(r"@([\w-]+)", lambda m: ids[m[1]], c) for c in case.commands)
    if arm == "ids":
        return f"click {ids[case.target]}\ndone"
    rect = next(e.rect for e in page.elements if page.keys[e.id] == case.target)
    return f"click_xy {rect.x + rect.w // 2} {rect.y + rect.h // 2}\ndone"


def write_synthetic(root: Path, pages: dict[str, Page]) -> None:
    for arm, case in jobs():
        scene = f"pick-{arm}-{case.id}"
        event = {"choices": [{"delta": {"content": ideal(arm, case, pages[case.page])}}]}
        end = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        record = {
            "synthetic": True,
            "request": {
                "purpose": PURPOSE,
                "scene": scene,
                "step": 0,
                "instruction_normalised": normalise(f"Instruction: {case.instruction}"),
                "image_bytes": 1,
            },
            "stats": {},
            "chunks": [[0, json.dumps(event)], [0, json.dumps(end)], [0, "[DONE]"]],
        }
        (root / f"{scene}.json").write_text(json.dumps(record))


async def ask(client: ModelClient, req: Request) -> str:
    return "".join([t async for t in client.stream(req)])


async def run_replay(pages: dict[str, Page]) -> dict[str, str]:
    delays = build_delays(load_recordings(data_dir() / "fixtures" / "probe"))
    with tempfile.TemporaryDirectory() as tmp:
        write_synthetic(Path(tmp), pages)
        server = ReplayServer(load_recordings(tmp), delays, allow_synthetic=True).start()
        client = ModelClient(base_url=server.base_url)
        try:
            return {f"{a}/{c.id}": await ask(client, request(a, c, pages[c.page])) for a, c in jobs()}
        finally:
            await client.aclose()
            server.stop()


def saved_answers(out: Path) -> dict[str, str]:
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "answers.json"
    return json.loads(saved.read_text()) if saved.exists() else {}


async def run_live(pages: dict[str, Page], out: Path) -> dict[str, str]:
    """One call per job, saved as it arrives; a rerun asks only what is still missing."""
    saved = out / "answers.json"
    answers = saved_answers(out)
    todo = [(a, c) for a, c in jobs() if f"{a}/{c.id}" not in answers]
    ledger = Ledger(data_dir() / "api-ledger.jsonl")
    used = ledger.used_today()
    if used + len(todo) > MAX_DAY_CALLS:
        raise SystemExit(f"{used} calls in 24 h; {len(todo)} more would pass {MAX_DAY_CALLS}")
    client = ModelClient(ledger=ledger, record_dir=out)
    failed = 0
    try:
        await client.connect()
        for arm, case in todo:
            try:
                answer = await ask(client, request(arm, case, pages[case.page]))
            except (BudgetExceeded, ModelError, httpx.HTTPError) as e:
                failed += 1
                print(f"{arm}/{case.id} ERROR {str(e)[:300]}", flush=True)
                if failed == 2:
                    print("two calls in a row failed: stopping", flush=True)
                    break
                await asyncio.sleep(getattr(e, "retry_after_s", None) or 60)
                continue  # left out; the next run asks it again
            failed = 0
            answers[f"{arm}/{case.id}"] = answer
            saved.write_text(json.dumps(answers, indent=1))
            print(f"{arm}/{case.id} {answer!r}", flush=True)
            reset = client.last_stats.ratelimit.get("x-ratelimit-reset-tokens", "")
            await asyncio.sleep((seconds(reset) or 25) + 1)
    finally:
        await client.aclose()
    return answers


async def run(args: argparse.Namespace) -> None:
    pages = await render()
    check_cases(pages)
    out = data_dir() / "fixtures" / "pick"
    if args.shots:
        for name, page in pages.items():
            (Path(args.shots) / f"{name}.jpg").write_bytes(page.jpeg)
    if args.replay:
        answers = await run_replay(pages)
    elif args.live:
        answers = await run_live(pages, out)
    else:
        answers = saved_answers(out)
    print(report(pages, answers))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--report", action="store_true")
    parser.add_argument("--shots", help="folder to write the page pictures to")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
