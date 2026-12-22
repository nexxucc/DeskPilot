"""SMOKE TEST on the real desktop with the live model: does the wiring work there. Not a benchmark.

    python -m bench.live_check               real desktop, live model (run it under the desktop lock)
    python -m bench.live_check --rehearse    the same steps headless with a stand-in model
    ... --voice                              either one with recorded clips heard through a virtual microphone
    python -m bench.live_check --kill-test   only the kill switch: no browser, no model, nothing is moved

Four tasks on our own local pages, at most six model calls, at most three minutes once the window is shared.
Instructions are scripted or recorded, never typed: Enter in a terminal would count as the user taking over,
and the terminal would have the keyboard. Escape pressed twice stops everything.
"""

import argparse
import asyncio
import contextlib
import json
import re
import sys
import time
import traceback
from pathlib import Path

from bench import headless, power, runner
from bench import voice as spoken
from bench.execute import OURS, Run
from bench.oracle import Oracle
from bench.replay import ReplayServer
from bench.report import segments
from bench.scenes.server import SceneServer
from deskpilot.infer.client import ModelClient, data_dir
from deskpilot.infer.ledger import BudgetExceeded
from deskpilot.main import DEMO_PORT, launch_demo_browser, real_screen, stop_browser
from deskpilot.observe import elements_cdp
from deskpilot.trace import Tracer, read_trace

# scroll, click a named target, type, a target that moves
TASKS = ("scroll-down", "first-result", "flights", "moved")
ROOT = Path(__file__).resolve().parents[1]
MAX_CALLS = 6
IMAGE_GAP_S = 25.0  # few calls with a picture are allowed in a minute
MAX_S = 180.0  # from the moment the window is shared
COUNTDOWN_S = 8
KILL_TEST_S = 10.0
KILL_TEST_WAIT_S = 20.0  # for the test of its own
REHEARSAL_DELAYS = {
    "ttft_ns": {"image": [400_000_000], "text": [200_000_000]},
    "gap_ns": [5_000_000],
    "tail_ns": [0],
}


class Abort(RuntimeError):
    """A precondition does not hold: nothing (more) is done."""


def first_error(error: BaseException) -> BaseException:
    """The error inside the groups that concurrent tasks wrap it in."""
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return error


def report_crash(error: Exception, folder: Path) -> str:
    """Keep the traceback beside the traces; return what to print, down to our own file and line."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "error.txt").write_text("".join(traceback.format_exception(error)))
    cause = first_error(error)
    frames = traceback.extract_tb(cause.__traceback__)
    ours = [f for f in frames if Path(f.filename).is_relative_to(ROOT) and ".venv" not in f.filename]
    where = f" at {(ours or frames)[-1].filename}:{(ours or frames)[-1].lineno}" if frames else ""
    text = f"Aborted: {type(cause).__name__}: {cause}{where}\nTraceback: {folder / 'error.txt'}"
    if "Start: refused or cancelled (code 2)" in str(cause):
        text += "\nThe share prompt closed, run the same command again."
    return text


def chosen(answer: str, context: str) -> list[str]:
    """Each command of an answer that names an element, with that element's line from the request."""
    elements = {line.split(" ", 1)[0]: line for line in context.splitlines() if re.match(r"[ea]\d+ ", line)}
    found = []
    for line in answer.splitlines():
        for name in re.findall(r"\b[ea]\d+\b", line.split('"')[0]):
            found.append(f"{line.strip()} -> {elements.get(name, f'{name} is not in the list')}")
    return found


class Capped(ModelClient):
    """Refuses the call after the last one this run may make, across all its clients.

    Each recorded answer also gets the element list it was chosen from.
    """

    def __init__(self, made: list, limit: int = MAX_CALLS, images: list | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.made, self.limit = made, limit
        self.images = images if images is not None else []  # when each call with a picture was made

    async def stream(self, req, **kwargs):
        if len(self.made) >= self.limit:
            raise BudgetExceeded(f"this run may make {self.limit} calls", float("inf"))
        self.made.append(req.scene)
        if req.image:
            self.images.append(time.monotonic())
        answer = ""
        try:
            async with contextlib.aclosing(super().stream(req, **kwargs)) as chunks:
                async for chunk in chunks:
                    answer += chunk
                    yield chunk
        finally:
            for line in chosen(answer, req.context):
                print(f"    chose: {line}", flush=True)

    def _record(self, req, *args) -> None:
        before = set(self.record_dir.glob("*.json"))
        super()._record(req, *args)
        for path in set(self.record_dir.glob("*.json")) - before:
            path.write_text(json.dumps(json.loads(path.read_text()) | {"context": req.context}))


def covered(placement) -> bool:
    """Whether any other window is over any part of this one."""
    w = placement.window
    return placement.blocked or any(
        o.x < w.x + w.w and w.x < o.x + o.w and o.y < w.y + w.h and w.y < o.y + o.h for o in placement.above
    )


async def require_front(stage) -> None:
    """Keys go to the focused window, so it has to be the demo browser, visible and with nothing over it."""
    elements = stage.screen.elements
    active = await elements_cdp.hypr.query("activewindow")
    if active.get("pid") != await elements.browser_pid() or await elements.window() is None:
        raise Abort("the demo browser is not the focused window on a visible workspace")
    placement = await elements._window_now()  # where the element lookup believes the window is
    if placement is None or covered(placement):
        raise Abort("another window covers part of the demo browser")


async def check_pointer(stage, scenes) -> None:
    """Move to a link on a local page and ask the page where the pointer arrived. No click, no model."""
    await stage.open(scenes.task_url("link", "pointer", 1))
    deadline = time.monotonic() + 5
    while not any(e["type"] == "ready" for e in scenes.events("pointer")):
        if time.monotonic() > deadline:
            raise Abort("the local test page did not load")
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.3)
    link = next((e for e in await stage.screen.elements.list() if e.name == "Read the full report"), None)
    if link is None:
        raise Abort("the link on the test page was not found on screen")
    await stage.evaluate("addEventListener('mousemove', e => window.seen = [e.clientX, e.clientY])")
    await stage.screen.device.move(link.rect.x + link.rect.w // 2, link.rect.y + link.rect.h // 2)
    await asyncio.sleep(0.3)
    seen = await stage.evaluate("window.seen")
    centre = await stage.evaluate(
        "(r => [r.x + r.width / 2, r.y + r.height / 2])"
        "(document.querySelector('[data-k=the-link]').getBoundingClientRect())"
    )
    if not seen or max(abs(a - b) for a, b in zip(seen, centre, strict=True)) > 3:
        raise Abort(f"the pointer did not land where expected: page saw {seen}, link centre {centre}")
    print(f"pointer check: ok (page saw {seen}, link centre {[round(c) for c in centre]})")


def describe(result: dict, trace: list[dict]) -> str:
    if result["status"] == "discarded":
        return f"discarded: {result.get('reason')}"
    stages = segments(trace)
    times = ", ".join(f"{name} {ms:.0f}" for name, ms in stages.items()) if stages else "not complete"
    failures = [e["reason"] for e in trace if e["ev"] == "goal_failed"]
    failed = f" | goal failed: {failures[0]}" if failures else ""
    return (
        f"outcome {result.get('outcome', result['status'])} | wrong actions {result.get('wrong', '?')}"
        f" (+{result.get('missed_click', '?')} missed clicks) | extra {result.get('extra', '?')}"
        f" | calls {result.get('calls', '?')}{failed}"
        f"\n    stage ms: {times}"
    )


def wait_before_next(images: list, earlier: int, gap_s: float, now: float) -> float:
    """Seconds to wait before the next task: `gap_s` for every picture call of the last one.

    Calls inside one task follow each other at once, as they would in use, so they are made up for here.
    """
    if not images:
        return 0.0
    return max(0.0, images[-1] + gap_s * max(1, len(images) - earlier) - now)


async def check(run: Run, out: Path, made: list, images: list, gap_s: float = IMAGE_GAP_S) -> dict[str, dict]:
    results = {}
    earlier = 0
    for number, task in enumerate(TASKS):
        if len(made) >= MAX_CALLS:
            print(f"{MAX_CALLS} calls made: stopping")
            break
        if number:
            await asyncio.sleep(wait_before_next(images, earlier, gap_s, time.monotonic()))
        earlier = len(images)
        await require_front(run.stage)
        spec = runner.RunSpec(f"smoke{number}", OURS, task, 0, 100 + number)
        for attempt in range(2):  # a fault of our own microphone is not the agent's: once more
            path = out / f"{spec.run_id}{'-again' * attempt}.jsonl"
            with Tracer(path, spec.run_id) as tracer:
                try:
                    page = await run(spec, tracer)
                except runner.Disturbed as error:
                    results[task] = {"status": "discarded", "reason": str(error)}
                    print(f"{task}: discarded: {error}", flush=True)
                    continue
                # a stand-in answer is judged here too: the run is a wiring check either way
                page = runner.PageData(page.events, page.offset_start_ns, page.offset_end_ns)
                results[task] = runner.evaluate(spec, page, path, tracer)
            break
        print(f"{task}: {describe(results[task], read_trace(path))}", flush=True)
    return results


def show_escape(gap_s: float | None) -> None:
    since = "" if gap_s is None else f", {gap_s:.2f} s after the one before"
    print(f"  Escape seen{since}", flush=True)


async def kill_test(timeout_s: float = KILL_TEST_WAIT_S, monitor=None) -> bool:
    """Watch the physical keyboard and nothing else, until Escape is pressed twice in time."""
    from deskpilot.execute.input import KILL_WITHIN_S, TakeoverMonitor

    passed = asyncio.Event()
    monitor = monitor or TakeoverMonitor()
    monitor.on_kill, monitor.on_escape = passed.set, show_escape
    monitor.start()
    try:
        print(f"Press Escape twice, less than {KILL_WITHIN_S:.1f} s apart.", flush=True)
        async with asyncio.timeout(timeout_s):
            await passed.wait()
    except TimeoutError:
        print(f"NOT passed: no double press within {timeout_s:.0f} s.")
        return False
    finally:
        monitor.close()
    print("PASSED")
    return True


def heard(voice: bool):
    """The recorded voice for a whole run, or None for scripted instructions."""
    return spoken.recorded() if voice else contextlib.nullcontext()


async def rehearse(out: Path, voice: bool = False) -> tuple[dict[str, dict], list]:
    """The same steps with nothing of the desktop: headless browser and stand-in model."""
    oracle, scenes, made, images = Oracle(), SceneServer().start(), [], []
    replay = ReplayServer({}, REHEARSAL_DELAYS, allow_synthetic=True, answer=oracle).start()
    try:
        async with headless.headless_stage() as stage, heard(voice) as ears:
            await check_pointer(stage, scenes)
            client = lambda: Capped(made, images=images, base_url=replay.base_url)  # noqa: E731
            run = Run(stage, scenes, replay, oracle, idle_s=1.0, client=client, voice=ears, measuring=False)
            return await check(run, out, made, images, gap_s=0), made
    finally:
        replay.stop()
        scenes.stop()


async def _start_browser():
    try:
        await asyncio.to_thread(elements_cdp._get_json, DEMO_PORT, "/json/version")
    except OSError:
        pass
    else:
        raise Abort(f"a browser already answers on port {DEMO_PORT}: close it first (it is not touched)")
    browser = launch_demo_browser("about:blank", DEMO_PORT)
    deadline = time.monotonic() + 20
    while True:
        try:
            await asyncio.to_thread(elements_cdp._get_json, DEMO_PORT, "/json/version")
            return browser
        except OSError:
            if time.monotonic() > deadline:
                stop_browser(browser)
                raise Abort("the demo browser did not start") from None
            await asyncio.sleep(0.2)


def _devices_left() -> list[str]:
    import evdev

    names = []
    for path in evdev.list_devices():
        with contextlib.suppress(OSError):
            device = evdev.InputDevice(path)
            if device.name.startswith("deskpilot"):
                names.append(device.name)
            device.close()
    return names


@contextlib.asynccontextmanager
async def shared_browser(scenes, on_kill):
    """A stage on the real desktop: our own browser, shared by the user, in front and the pointer proven."""
    browser = await _start_browser()
    try:
        print("In the share prompt pick the demo browser window, titled 'about:blank ...'.", flush=True)
        async with real_screen(DEMO_PORT, on_kill=on_kill) as screen:
            print("Capture proof: ok.", flush=True)
            targets = await asyncio.to_thread(elements_cdp._get_json, DEMO_PORT, "/json/list")
            target = next(t for t in targets if t["type"] == "page")
            session = await elements_cdp.CdpSession.open(target["webSocketDebuggerUrl"])
            try:
                stage = headless.HeadlessStage(screen, session, None)  # the same calls on a real browser
                print("Click the demo browser window now, then take your hands off.", flush=True)
                for left in range(COUNTDOWN_S, 0, -1):
                    print(f"  {left}", flush=True)
                    await asyncio.sleep(1)
                await require_front(stage)
                await check_pointer(stage, scenes)
                yield stage
            finally:
                await session.close()
    finally:
        stop_browser(browser)


async def desktop(out: Path, voice: bool = False) -> None:
    record = data_dir() / "fixtures" / "live-check"
    await Capped([]).aclose()  # fails now, not later, if there is no API key
    task = asyncio.current_task()
    made: list = []
    images: list = []
    scenes = SceneServer().start()
    try:
        async with heard(voice) as ears, shared_browser(scenes, task.cancel) as stage:
            async with asyncio.timeout(MAX_S):
                client = lambda: Capped(made, images=images, record_dir=record)  # noqa: E731
                run = Run(stage, scenes, client=client, max_s=12.0, voice=ears, measuring=False)
                await check(run, out, made, images)
            print(f"Now test the kill switch: press Escape twice (within {KILL_TEST_S:.0f} s).", flush=True)
            stage.screen.takeover.on_escape = show_escape
            await asyncio.sleep(KILL_TEST_S)
            print("Escape twice was NOT seen.")
    finally:
        scenes.stop()
        await asyncio.sleep(0.3)
        left = _devices_left()
        print(f"Input devices released: {'yes' if not left else f'NO, still there: {left}'}")
        print(f"SMOKE TEST, not a benchmark. {len(made)} live calls. Traces in {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rehearse", action="store_true", help="headless, stand-in model, no desktop")
    parser.add_argument("--voice", action="store_true", help="instructions from recorded clips, heard")
    parser.add_argument("--kill-test", action="store_true", help="only try the kill switch")
    args = parser.parse_args()
    if args.kill_test:
        sys.exit(0 if asyncio.run(kill_test()) else 1)
    prefix = "rehearsal-" if args.rehearse else ""
    out = data_dir() / "tmp" / "live-check" / f"{prefix}{int(time.time())}"
    if args.voice:  # only a smoke test, so it goes on whatever the machine is like
        state = power.measure()
        print(f"Machine: {state.describe()}")
        if not state.mains:
            print(f"WARNING: {power.ON_BATTERY}. Times with the recogniser in them will be too long.")
    try:
        if args.rehearse:
            _, made = asyncio.run(rehearse(out, args.voice))
            print(f"Rehearsal only. {len(made)} stand-in calls. Traces in {out}")
        else:
            asyncio.run(desktop(out, args.voice))
    except asyncio.CancelledError:
        print("Stopped by Escape twice.")
    except TimeoutError:
        sys.exit(f"Aborted: the {MAX_S:.0f} s limit was reached")
    except Exception as error:  # say why, after everything has been released
        if isinstance(first_error(error), Abort):
            sys.exit(f"Aborted: {first_error(error)}")
        sys.exit(report_crash(error, out))


if __name__ == "__main__":
    main()
