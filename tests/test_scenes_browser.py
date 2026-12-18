"""Drive every task page with real browser input in a headless browser with a throwaway profile."""

import asyncio
import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest
import websockets

from bench.scenes import tasks
from bench.scenes.server import SceneServer

BROWSER = shutil.which("chromium") or shutil.which("brave") or "/opt/brave-origin-bin/brave"
pytestmark = pytest.mark.skipif(not Path(BROWSER).exists(), reason="no Chromium-based browser")


class Cdp:
    def __init__(self, ws):
        self.ws, self.n = ws, 0

    async def call(self, method, **params):
        self.n += 1
        await self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            msg = json.loads(await asyncio.wait_for(self.ws.recv(), 10))
            if msg.get("id") == self.n:
                return msg["result"]

    async def js(self, expr):
        result = await self.call("Runtime.evaluate", expression=expr, returnByValue=True)
        return result["result"].get("value")

    async def click(self, key):
        x, y = await self.js(
            f"(()=>{{const r=document.querySelector('[data-k={key}]').getBoundingClientRect();"
            "return [r.x+r.width/2,r.y+r.height/2]})()"
        )
        for kind in ("mousePressed", "mouseReleased"):
            await self.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)

    async def scroll(self, dy):
        await self.call("Input.dispatchMouseEvent", type="mouseWheel", x=640, y=360, deltaX=0, deltaY=dy)

    async def type(self, text):
        await self.call("Input.insertText", text=text)

    async def enter(self):
        for kind in ("keyDown", "keyUp"):
            params = {"type": kind, "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13}
            if kind == "keyDown":
                params["text"] = "\r"
            await self.call("Input.dispatchKeyEvent", **params)


@pytest.fixture(scope="module")
def browser(tmp_path_factory):
    profile = tmp_path_factory.mktemp("profile")
    proc = subprocess.Popen(
        [
            BROWSER,
            "--headless=new",
            "--remote-debugging-port=0",
            f"--user-data-dir={profile}",
            "--window-size=1280,720",
            "--no-first-run",
            "--disable-background-networking",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        port_file = profile / "DevToolsActivePort"
        deadline = time.monotonic() + 20
        while not (port_file.exists() and port_file.read_text().strip()):
            assert time.monotonic() < deadline and proc.poll() is None, "browser did not start"
            time.sleep(0.05)
        port = port_file.read_text().split()[0]
        new = urllib.request.Request(f"http://127.0.0.1:{port}/json/new?about:blank", method="PUT")
        yield json.load(urllib.request.urlopen(new, timeout=5))["webSocketDebuggerUrl"]
    finally:
        proc.terminate()
        proc.wait(timeout=10)


async def _until(check, what):
    deadline = time.monotonic() + 5
    while not check():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.02)


async def _solve(cdp, server, run, task_id, seed):
    """The ideal agent for each task, using only real input."""

    def seen(kind):
        return any(e["type"] == kind for e in server.events(run))

    if task_id in ("first-result", "moved", "covered"):
        if task_id != "first-result":
            server.mutate(run)
            await _until(lambda: seen("uncovered" if task_id == "covered" else "mutated"), "page change")
        await cdp.click("result-1")
    elif task_id == "dismiss":
        await cdp.click("close")
    elif task_id == "scroll-down":
        await cdp.scroll(300)
    elif task_id == "link":
        await cdp.click("the-link")
    elif task_id == "flights":
        await cdp.click("query")
        await cdp.type("flights to London")
        await cdp.enter()
    elif task_id == "latest-post":
        await cdp.click("nav-posts")
        await cdp.click(f"post-{tasks._latest_post(tasks._rng(task_id, seed))}")
    elif task_id == "reduced-motion":
        await cdp.click("nav-accessibility")
        await cdp.click("reduced-motion")
    elif task_id == "vanished":
        server.mutate(run)
        await _until(lambda: seen("mutated"), "page change")
    elif task_id == "replaced":
        await cdp.scroll(-300)


async def test_every_task_can_be_solved_and_is_scored_from_real_input(browser):
    server = SceneServer().start()
    try:
        async with websockets.connect(browser, max_size=None) as ws:
            cdp = Cdp(ws)
            await cdp.call("Page.enable")
            for i, task_id in enumerate(tasks.TASKS):
                run = f"r{i}"
                await cdp.call("Page.navigate", url=server.task_url(task_id, run, seed=7))
                await _until(
                    lambda run=run: (
                        run in server.runs and any(e["type"] == "ready" for e in server.events(run))
                    ),
                    f"{task_id} ready",
                )
                await asyncio.sleep(0.1)
                await _solve(cdp, server, run, task_id, 7)
                await _until(lambda run=run: server.result(run)["score"]["success"], f"{task_id} success")
                await asyncio.sleep(0.1)
                score = server.result(run)["score"]
                assert score["success"] and score["wrong"] == [], (task_id, server.events(run))
    finally:
        server.stop()


async def test_an_idle_agent_succeeds_on_no_page(browser):
    server = SceneServer().start()
    try:
        async with websockets.connect(browser, max_size=None) as ws:
            cdp = Cdp(ws)
            for i, task_id in enumerate(tasks.TASKS):
                run = f"idle{i}"
                await cdp.call("Page.navigate", url=server.task_url(task_id, run, seed=7))
                await _until(
                    lambda run=run: (
                        run in server.runs and any(e["type"] == "ready" for e in server.events(run))
                    ),
                    f"{task_id} ready",
                )
                if tasks.TASKS[task_id].mutation:
                    server.mutate(run)
                await asyncio.sleep(0.2)
                verdict = server.result(run)["score"]
                assert tasks.outcome(verdict, []) != "success", task_id
                assert verdict["wrong"] == [], task_id
    finally:
        server.stop()
