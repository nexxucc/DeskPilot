"""A headless browser with a throwaway profile standing in for the desktop.

Only the three things that touch the machine are replaced: the window capture (DevTools screenshots), the
virtual pointer and keyboard (DevTools input) and the window manager's answers. Element lookup, the change
gate, the privacy proof, the scheduler and the executor are the real ones. Times from here are not results.
"""

import asyncio
import base64
import contextlib
import io
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from deskpilot.main import Screen
from deskpilot.observe import elements_cdp
from deskpilot.observe.capture import Frame
from deskpilot.observe.privacy import WindowProof

SIZE = (1280, 720)
BROWSER = next(filter(None, (shutil.which("chromium"), shutil.which("brave"))), "/opt/brave-origin-bin/brave")

# key name -> (DOM key, virtual key code, text)
_KEYS = {
    "enter": ("Enter", 13, "\r"), "return": ("Enter", 13, "\r"), "escape": ("Escape", 27, ""),
    "esc": ("Escape", 27, ""), "tab": ("Tab", 9, ""), "space": (" ", 32, " "),
    "backspace": ("Backspace", 8, ""), "delete": ("Delete", 46, ""), "up": ("ArrowUp", 38, ""),
    "down": ("ArrowDown", 40, ""), "left": ("ArrowLeft", 37, ""), "right": ("ArrowRight", 39, ""),
    "home": ("Home", 36, ""), "end": ("End", 35, ""), "pageup": ("PageUp", 33, ""),
    "pagedown": ("PageDown", 34, ""),
}  # fmt: skip
_MODIFIERS = {"alt": 1, "ctrl": 2, "control": 2, "super": 4, "meta": 4, "shift": 8}


class Window:
    """Where the pretend browser window is on the pretend screen. Move it to test a moved window."""

    def __init__(self) -> None:
        self.x, self.y = 0, 0
        self.pid = 0

    WORKSPACE = {"id": 1, "address": "0x100", "name": "1", "type": "normal"}
    NO_SPECIAL = {"address": "", "name": "", "type": ""}

    async def query(self, command: str):
        """The window manager queries the element lookup makes."""
        if command == "monitors":
            monitor = {"id": 0, "scale": 1, "activeWorkspace": self.WORKSPACE}
            return [monitor | {"specialWorkspace": self.NO_SPECIAL}]
        client = {
            "address": "0x1", "pid": self.pid, "title": "Demo page", "class": "demo-browser",
            "monitor": 0, "workspace": self.WORKSPACE, "at": [self.x, self.y], "size": list(SIZE),
            "floating": False, "fullscreen": 0, "hidden": False,
        }  # fmt: skip
        return [client] if command == "clients" else client


class CdpCapture:
    """Screenshots at a steady rate; like the compositor, a frame only when something changed."""

    def __init__(self, session: elements_cdp.CdpSession) -> None:
        self.session = session
        self.latest: Frame | None = None
        self.stream = 1
        self._interval_s = 0.1
        self._seq = 0
        self._new = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._last = b""

    def start(self) -> None:
        self._task = asyncio.create_task(self._poll())

    def set_active(self, active: bool) -> None:
        self._interval_s = 0.03 if active else 0.1

    async def _poll(self) -> None:
        while True:
            started = time.monotonic_ns()
            try:
                shot = await self.session.call("Page.captureScreenshot", format="png", optimizeForSpeed=True)
            except (elements_cdp.CdpError, TimeoutError):  # mid-navigation
                shot = None
            if shot and (data := base64.b64decode(shot["data"])) != self._last:
                self._last = data
                rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
                pixels = np.dstack([rgb[:, :, ::-1], np.full(rgb.shape[:2], 255, np.uint8)])
                pixels.flags.writeable = False
                self._seq += 1
                self.latest = Frame(self._seq, started, time.monotonic_ns(), pixels, self.stream)
                self._new.set()
            await asyncio.sleep(self._interval_s)

    async def next_frame(self, after_seq: int = 0) -> Frame:
        while self.latest is None or self.latest.seq <= after_seq:
            self._new.clear()
            await self._new.wait()
        return self.latest

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)


class CdpDevice:
    """`InputDevice` over DevTools. Takes screen points, like the real one."""

    def __init__(self, session: elements_cdp.CdpSession, window: Window) -> None:
        self.session, self.window = session, window
        self.at = (0, 0)
        self._clicked: tuple[float, tuple[int, int]] = (0.0, (-1, -1))

    async def position(self) -> tuple[int, int]:
        return self.at

    async def _mouse(self, kind: str, **params) -> None:
        x, y = self.at[0] - self.window.x, self.at[1] - self.window.y
        await self.session.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, **params)

    async def move(self, x: int, y: int) -> None:
        self.at = (x, y)
        await self._mouse("mouseMoved")

    async def click(self, button: str = "left") -> None:
        now = time.monotonic()
        double = self._clicked[1] == self.at and now - self._clicked[0] < 0.3
        self._clicked = (now, self.at)
        for kind in ("mousePressed", "mouseReleased"):
            await self._mouse(kind, button=button, clickCount=2 if double else 1)

    async def scroll(self, dx: int, dy: int) -> None:
        await self._mouse("mouseWheel", deltaX=dx * 100, deltaY=dy * 100)

    async def key(self, combo: str) -> None:
        *held, name = combo.lower().split("+")
        modifiers = sum(_MODIFIERS[h] for h in held)
        key, code, text = _KEYS.get(name) or (name, ord(name.upper()), name)
        if modifiers & ~_MODIFIERS["shift"]:
            text = ""
        for kind in ("keyDown", "keyUp"):
            params = {"type": kind, "key": key, "windowsVirtualKeyCode": code, "modifiers": modifiers}
            if kind == "keyDown" and text:
                params["text"] = text
            await self.session.call("Input.dispatchKeyEvent", **params)

    async def text(self, text: str) -> None:
        await self.session.call("Input.insertText", text=text)


class _NoTakeover:
    def last_input_ns(self) -> None:
        return None


class HeadlessStage:
    """What a run needs: the screen, a way to open a page and the page's clock."""

    def __init__(self, screen: Screen, session: elements_cdp.CdpSession, window: Window) -> None:
        self.screen, self.session, self.window = screen, session, window

    async def open(self, url: str) -> None:
        await self.session.call("Page.navigate", url=url)

    async def evaluate(self, expression: str):
        reply = await self.session.call("Runtime.evaluate", expression=expression, returnByValue=True)
        return reply["result"].get("value")

    async def page_now_ms(self) -> float:
        return await self.evaluate("performance.timeOrigin + performance.now()")


@contextlib.asynccontextmanager
async def headless_stage():
    window = Window()
    real_hypr = elements_cdp.hypr
    with tempfile.TemporaryDirectory(prefix="deskpilot-headless-") as profile:
        process = subprocess.Popen(  # noqa: ASYNC220 (returns at once)
            [BROWSER, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={profile}",
             f"--window-size={SIZE[0]},{SIZE[1]}", "--no-first-run", "--disable-background-networking",
             "about:blank"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )  # fmt: skip
        elements = capture = session = None
        try:
            port_file = Path(profile) / "DevToolsActivePort"
            deadline = time.monotonic() + 20
            while not (port_file.exists() and port_file.read_text().strip()):
                if time.monotonic() > deadline or process.poll() is not None:
                    raise RuntimeError("headless browser did not start")
                await asyncio.sleep(0.05)
            port = int(port_file.read_text().split()[0])
            elements_cdp.hypr = SimpleNamespace(query=window.query)
            elements = elements_cdp.CdpElements(port)
            window.pid = await elements.browser_pid()
            targets = await asyncio.to_thread(elements_cdp._get_json, port, "/json/list")
            page = next(t for t in targets if t["type"] == "page")
            session = await elements_cdp.CdpSession.open(page["webSocketDebuggerUrl"])
            await session.call(
                "Emulation.setDeviceMetricsOverride",
                width=SIZE[0],
                height=SIZE[1],
                deviceScaleFactor=1,
                mobile=False,
            )
            capture = CdpCapture(session)
            capture.start()
            device = CdpDevice(session, window)
            proof = WindowProof(capture, elements)
            await capture.next_frame()
            if not await proof.prove():
                raise RuntimeError("the privacy pattern was not seen in the headless capture")
            screen = Screen(elements, capture, device, _NoTakeover(), device, proof)
            yield HeadlessStage(screen, session, window)
        finally:
            elements_cdp.hypr = real_hypr
            if capture:
                await capture.close()
            if session:
                await session.close()
            if elements:
                await elements.close()
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=10)
