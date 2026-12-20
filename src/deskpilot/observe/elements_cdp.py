"""On-screen elements of the demo browser, read over the DevTools protocol (localhost only).

Positions are physical screen pixels. They assume the browser's own interface is above the page
(tab strip, toolbar) and nothing is docked beside or below it.
"""

from __future__ import annotations

import asyncio
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import websockets

from deskpilot.observe import hypr
from deskpilot.state import Element, Located, Rect

SCRIPT = (Path(__file__).parent / "elements.js").read_text()
CALL_TIMEOUT_S = 1.0


class CdpError(RuntimeError):
    pass


class CdpSession:
    """One DevTools websocket. Calls may overlap."""

    def __init__(self, ws: websockets.ClientConnection) -> None:
        self._ws = ws
        self._next = 0
        self._waiting: dict[int, asyncio.Future] = {}
        self._reader = asyncio.create_task(self._read())

    @classmethod
    async def open(cls, url: str) -> CdpSession:
        return cls(await websockets.connect(url, max_size=None, proxy=None))

    async def _read(self) -> None:
        try:
            async for raw in self._ws:
                message = json.loads(raw)
                future = self._waiting.pop(message.get("id"), None)
                if future is not None and not future.done():
                    future.set_result(message)
        except websockets.ConnectionClosed:
            pass
        finally:
            for future in self._waiting.values():
                if not future.done():
                    future.set_exception(CdpError("connection closed"))

    @property
    def closed(self) -> bool:
        return self._reader.done()

    async def call(self, method: str, **params: Any) -> dict:
        if self._reader.done():
            raise CdpError("connection closed")
        self._next += 1
        number = self._next
        future = self._waiting[number] = asyncio.get_running_loop().create_future()
        try:
            async with asyncio.timeout(CALL_TIMEOUT_S):
                await self._ws.send(json.dumps({"id": number, "method": method, "params": params}))
                reply = await future
        finally:
            self._waiting.pop(number, None)
        if "error" in reply:
            raise CdpError(f"{method}: {reply['error'].get('message')}")
        return reply["result"]

    async def close(self) -> None:
        await self._ws.close()
        await self._reader


def _get_json(port: int, path: str) -> Any:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{port}{path}", timeout=CALL_TIMEOUT_S) as response:
        return json.load(response)


# pages a new profile shows in place of the address it was started with
START_PAGES = ("chrome://brave-origin-startup", "chrome://welcome", "brave://welcome")


async def open_in_front(port: int, url: str, timeout_s: float = 15.0, settle_s: float = 1.0) -> bool:
    """If a just started browser shows its start page, open `url` in a tab in front of it.

    The start page stays open behind, for the person to answer: nothing is chosen for them.
    True if a tab was opened."""

    async def pages() -> list[str]:
        targets = await asyncio.to_thread(_get_json, port, "/json/list")
        return [t["url"] for t in targets if t["type"] == "page"]

    async with asyncio.timeout(timeout_s):
        while True:
            try:
                if await pages():
                    break
            except (OSError, ValueError):  # not listening yet
                pass
            await asyncio.sleep(0.1)
    await asyncio.sleep(settle_s)  # the start page takes the first tab's place a moment later
    if not any(page.startswith(START_PAGES) for page in await pages()):
        return False
    version = await asyncio.to_thread(_get_json, port, "/json/version")
    session = await CdpSession.open(version["webSocketDebuggerUrl"])
    try:
        tab = (await session.call("Target.createTarget", url=url))["targetId"]
        await session.call("Target.activateTarget", targetId=tab)
    finally:
        await session.close()
    return True


@dataclass(frozen=True)
class Placement:
    """Where the page viewport is on screen, and what of it other windows hide."""

    origin: tuple[float, float]
    focused: bool  # key presses go to the browser
    above: tuple[Rect, ...] = ()  # windows that may be drawn over it
    window: Rect = Rect(0, 0, 0, 0)  # the whole browser window
    app: str = ""
    blocked: bool = False  # another window covers the whole workspace


def _workspace(ref: dict | None) -> str | None:
    """A key every kind of workspace has (a special one has no "id"). None for "no workspace shown"."""
    return (ref or {}).get("address") or (ref or {}).get("name") or None


def place(clients: list, monitors: list, active: dict, pid: int, view: dict) -> Placement | None:
    """None if the page's window is not on a visible workspace."""
    monitor_by_id = {m["id"]: m for m in monitors}
    overlays = {_workspace(m.get("specialWorkspace")) for m in monitors} - {None}
    shown = overlays | {_workspace(m["activeWorkspace"]) for m in monitors}
    visible = [c for c in clients if _workspace(c["workspace"]) in shown and not c.get("hidden")]
    mine = [c for c in visible if c["pid"] == pid and c["title"].startswith(view["title"])]
    if not mine:
        return None
    window = next((c for c in mine if c["address"] == active.get("address")), mine[0])
    scale = monitor_by_id[window["monitor"]]["scale"]
    width, height = (side * view["dpr"] for side in view["inner"])
    x = window["at"][0] * scale + (window["size"][0] * scale - width) / 2
    y = window["at"][1] * scale + window["size"][1] * scale - height
    others = [c for c in visible if c["address"] != window["address"]]
    here = _workspace(window["workspace"])
    special = overlays - {here}
    # fullscreen or maximised beside it, or anything on a special workspace shown over it
    blocked = any(c.get("fullscreen") and _workspace(c["workspace"]) == here for c in others)
    above = tuple(
        Rect(*(round(v * scale) for v in (*c["at"], *c["size"])))
        for c in others
        if c.get("floating") or _workspace(c["workspace"]) in special
    )
    frame = Rect(*(round(v * scale) for v in (*window["at"], *window["size"])))
    focused = active.get("address") == window["address"]
    return Placement((x, y), focused and not blocked, above, frame, window.get("class", ""), blocked)


class CdpElements:
    """The `ElementProvider` for the browser."""

    def __init__(self, port: int = 9333) -> None:
        self.port = port
        self._browser_pid: int | None = None
        self._tab: CdpSession | None = None  # the showing one
        self._context = 0
        # Sessions stay open across tab switches: a new one would get a new script world, and with it
        # new node numbers for the same elements.
        self._tabs: dict[str, CdpSession] = {}
        self._ids: dict[str, str] = {}  # fingerprint -> "e17"
        self._nodes: dict[str, tuple[str, int]] = {}  # "e17" -> (document, node number)
        self._lock = asyncio.Lock()  # guards (re)attaching

    # --- connection ---

    async def browser_pid(self) -> int:
        """The demo browser: the privacy guard allows its windows and no other browser's."""
        if self._browser_pid is None:
            version = await asyncio.to_thread(_get_json, self.port, "/json/version")
            session = await CdpSession.open(version["webSocketDebuggerUrl"])
            try:
                info = await session.call("SystemInfo.getProcessInfo")
            finally:
                await session.close()
            self._browser_pid = next(p["id"] for p in info["processInfo"] if p["type"] == "browser")
        return self._browser_pid

    async def _isolate(self, tab: CdpSession) -> int:
        frame = (await tab.call("Page.getFrameTree"))["frameTree"]["frame"]["id"]
        world = await tab.call("Page.createIsolatedWorld", frameId=frame, worldName="deskpilot")
        context = world["executionContextId"]
        await self._evaluate(tab, context, SCRIPT)
        return context

    @staticmethod
    async def _evaluate(tab: CdpSession, context: int, expression: str) -> Any:
        reply = await tab.call(
            "Runtime.evaluate", expression=expression, contextId=context, returnByValue=True
        )
        if "exceptionDetails" in reply:
            raise CdpError(reply["exceptionDetails"].get("text", "script failed"))
        return reply["result"].get("value")

    async def _attach(self) -> None:
        """Find the tab that is showing."""
        targets = await asyncio.to_thread(_get_json, self.port, "/json/list")
        pages = {t["id"]: t for t in targets if t["type"] == "page"}
        for closed in set(self._tabs) - set(pages):
            await self._tabs.pop(closed).close()
        for ident, target in pages.items():
            try:
                tab = self._tabs.get(ident)
                if tab is None or tab.closed:
                    tab = self._tabs[ident] = await CdpSession.open(target["webSocketDebuggerUrl"])
                context = await self._isolate(tab)  # same session and document: same world
                if (await self._evaluate(tab, context, "dp.view()"))["visible"]:
                    self._tab, self._context = tab, context
                    return
            except (CdpError, TimeoutError):
                continue
        raise CdpError("no visible page")

    async def _run(self, expression: str) -> dict:
        """Evaluate in the showing tab, following navigations and tab switches."""
        async with self._lock:
            if self._tab is not None:
                try:
                    result = await self._evaluate(self._tab, self._context, expression)
                    if result["visible"]:
                        return result
                except CdpError:
                    pass  # navigated: the script world is gone
                self._tab = None
            await self._attach()
            return await self._evaluate(self._tab, self._context, expression)

    async def _placement(self, view: dict) -> Placement | None:
        pid = await self.browser_pid()
        clients, monitors, active = await asyncio.gather(
            hypr.query("clients"), hypr.query("monitors"), hypr.query("activewindow")
        )
        return place(clients, monitors, active, pid, view)

    # --- ElementProvider ---

    def _element(self, view: dict, raw: dict, placement: Placement) -> Element:
        fp = "|".join(("cdp", raw["role"], raw["name"], raw["path"], f"{view['doc']}:{raw['n']}"))
        ident = self._ids.setdefault(fp, f"e{len(self._ids) + 1}")
        self._nodes[ident] = (view["doc"], raw["n"])
        return Element(
            id=ident,
            fp=fp,
            source="cdp",
            role=raw["role"],
            name=raw["name"],
            rect=self._screen_rect(view, raw["rect"], placement),
            enabled=raw["status"] != "disabled",
            editable=raw["editable"],
            window=view["title"],
        )

    @staticmethod
    def _screen_rect(view: dict, rect: list[float], placement: Placement) -> Rect:
        x, y, w, h = (v * view["dpr"] for v in rect)
        return Rect(round(placement.origin[0] + x), round(placement.origin[1] + y), round(w), round(h))

    @staticmethod
    def _hidden(rect: Rect, placement: Placement) -> bool:
        x, y = rect.x + rect.w // 2, rect.y + rect.h // 2
        return placement.blocked or any(
            o.x <= x < o.x + o.w and o.y <= y < o.y + o.h for o in placement.above
        )

    async def list(self) -> tuple[Element, ...]:
        """Elements a click would reach now, plus disabled ones. Empty if the page is not on screen."""
        view = await self._run("dp.list()")
        placement = await self._placement(view)
        if placement is None:
            return ()
        elements = (
            self._element(view, raw, placement) for raw in view["elements"] if raw["status"] != "covered"
        )
        return tuple(el for el in elements if not self._hidden(el.rect, placement))

    async def locate(self, el: Element) -> Located:
        if el.id not in self._nodes:
            return Located("gone", None)
        document, number = self._nodes[el.id]
        view = await self._run(f"dp.locate({int(number)})")
        raw = view["element"]
        if view["doc"] != document or raw["status"] == "gone":
            return Located("gone", None)
        if (raw["role"], raw["name"]) != (el.role, el.name):
            return Located("gone", None)
        if raw["status"] == "disabled":
            return Located("disabled", None)
        placement = await self._placement(view)
        if placement is None:
            return Located("covered", None)
        rect = self._screen_rect(view, raw["rect"], placement)
        if raw["status"] == "covered" or self._hidden(rect, placement):
            return Located("covered", None)
        return Located("same" if rect == el.rect else "moved", rect)

    async def focused(self) -> Element | None:
        view = await self._run("dp.focused()")
        if view["element"] is None:
            return None
        placement = await self._placement(view)
        if placement is None or not placement.focused:
            return None
        return self._element(view, view["element"], placement)

    # --- for the capture ---

    async def window(self) -> tuple[Rect, str, str] | None:
        """(screen rectangle, page title, application) of the demo window, None if it is not on screen."""
        view = await self._run("dp.view()")
        placement = await self._placement(view)
        return None if placement is None else (placement.window, view["title"], placement.app)

    async def _window_now(self) -> Placement | None:
        return await self._placement(await self._run("dp.view()"))

    def _inside(self, x: int, y: int, placement: Placement | None) -> bool:
        if placement is None:
            return False
        w = placement.window
        inside = w.x <= x < w.x + w.w and w.y <= y < w.y + w.h
        return inside and not self._hidden(Rect(x, y, 0, 0), placement)

    async def reaches(self, x: int, y: int) -> bool:
        """Whether input at screen point (x, y) would land in the demo window.

        The capture shows the window even when something covers it, so pixels alone cannot tell.
        """
        return self._inside(x, y, await self._window_now())

    async def on_screen(self, x: int, y: int) -> tuple[int, int] | None:
        """Frame point -> screen point with the window position read now. None if off screen or covered."""
        placement = await self._window_now()
        if placement is None:
            return None
        point = (placement.window.x + x, placement.window.y + y)
        return point if self._inside(*point, placement) else None

    async def show_pattern(self, colours: list[str], grid: int) -> tuple[float, float]:
        view = await self._run(f"dp.pattern({json.dumps(colours)}, {int(grid)})")
        width, height = (side * view["dpr"] for side in view["inner"])
        return width, height

    async def clear_pattern(self) -> None:
        await self._run("dp.clearPattern()")

    # --- navigation ---

    async def goto(self, url: str) -> None:
        await self._run("dp.view()")
        reply = await self._tab.call("Page.navigate", url=url)
        if reply.get("errorText"):
            raise CdpError(reply["errorText"])

    async def close(self) -> None:
        async with self._lock:
            self._tab = None
            while self._tabs:
                await self._tabs.popitem()[1].close()
