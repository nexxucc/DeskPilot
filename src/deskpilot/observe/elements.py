"""Picks the element provider for the active window: demo browser -> DevTools, other allowed apps -> AT-SPI.

Kitty has no tree: it gets one "terminal" element, the window's inside. Other windows give an empty list.
Ids stay unique for the session because each provider numbers its own elements with its own prefix.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from deskpilot.observe import hypr
from deskpilot.observe.elements_atspi import AtspiElements, Placement, element_id, place
from deskpilot.state import Element, ElementProvider, Located

NO_TREE = ("kitty",)  # allowed apps that expose no accessibility tree
WITH_TREE = ("org.gnome.nautilus", "org.gnome.calculator", "libreoffice")


def kind_of(app_class: str, pid: int, browser_pid: int | None) -> str | None:
    """ "cdp", "atspi", "none" (allowed, no tree) or None (not an app we read)."""
    lowered = app_class.lower()
    if browser_pid is not None and pid == browser_pid:
        return "cdp"
    if lowered.startswith(WITH_TREE):
        return "atspi"
    if lowered in NO_TREE:
        return "none"
    return None


class TerminalElements:
    """Kitty has no accessibility tree: one element, the window's inside, tells the agent it can type."""

    def __init__(self, pid: int, title: str) -> None:
        self.pid, self.title = pid, title

    async def _place(self) -> Placement | None:
        clients, monitors, active = await asyncio.gather(
            hypr.query("clients"), hypr.query("monitors"), hypr.query("activewindow")
        )
        return place(clients, monitors, active, self.pid, self.title)

    @staticmethod
    def _element(p: Placement) -> Element:
        fp = f"atspi|{p.app}|{p.address}|terminal|Terminal"
        return Element(element_id(fp), fp, "atspi", "terminal", "Terminal", p.window, True, True, p.address)

    async def list(self) -> tuple[Element, ...]:
        p = await self._place()
        return () if p is None or p.blocked else (self._element(p),)

    async def locate(self, el: Element) -> Located:
        p = await self._place()
        if p is None or p.address != el.window:
            return Located("gone", None)
        w = p.window
        if p.blocked or any(
            o.x <= w.x + w.w // 2 < o.x + o.w and o.y <= w.y + w.h // 2 < o.y + o.h for o in p.above
        ):
            return Located("covered", None)
        return Located("same" if w == el.rect else "moved", w)

    async def focused(self) -> Element | None:
        p = await self._place()
        return self._element(p) if p is not None and p.focused and not p.blocked else None

    async def reaches(self, x: int, y: int) -> bool:
        p = await self._place()
        if p is None or p.blocked:
            return False
        w = p.window
        return (
            w.x <= x < w.x + w.w
            and w.y <= y < w.y + w.h
            and not any(o.x <= x < o.x + o.w and o.y <= y < o.y + o.h for o in p.above)
        )

    async def on_screen(self, x: int, y: int) -> tuple[int, int] | None:
        p = await self._place()
        if p is None:
            return None
        point = (p.window.x + x, p.window.y + y)
        return point if await self.reaches(*point) else None


class DesktopElements:
    """`ElementProvider` for the active window. Whether it may be used is the privacy guard's decision."""

    def __init__(
        self,
        browser: ElementProvider | None = None,
        browser_pid: Callable[[], Awaitable[int]] | None = None,
    ) -> None:
        self.browser = browser
        self._browser_pid = browser_pid
        self._atspi: dict[tuple[int, str], AtspiElements] = {}
        self._terminals: dict[tuple[int, str], TerminalElements] = {}
        self._owner: dict[str, ElementProvider] = {}

    async def _active(self) -> tuple[str, ElementProvider | None]:
        active = await hypr.query("activewindow")
        if not active or not active.get("pid"):
            return "none", None
        browser_pid = await self._browser_pid() if self._browser_pid else None
        kind = kind_of(active.get("class", ""), active["pid"], browser_pid)
        if kind == "cdp":
            return kind, self.browser
        if kind == "none":
            key = (active["pid"], active["title"])
            if key not in self._terminals:
                self._terminals[key] = TerminalElements(active["pid"], active["title"])
            return kind, self._terminals[key]
        if kind != "atspi":
            return kind or "none", None
        key = (active["pid"], active["title"])
        if key not in self._atspi:
            self._atspi[key] = AtspiElements(active["pid"], active["title"], active["class"])
        return kind, self._atspi[key]

    async def list(self) -> tuple[Element, ...]:
        _, provider = await self._active()
        if provider is None:
            return ()
        elements = await provider.list()
        for el in elements:
            self._owner[el.id] = provider
        return elements

    async def locate(self, el: Element) -> Located:
        provider = self._owner.get(el.id)
        return Located("gone", None) if provider is None else await provider.locate(el)

    async def focused(self) -> Element | None:
        _, provider = await self._active()
        return None if provider is None else await provider.focused()

    async def reaches(self, x: int, y: int) -> bool:
        _, provider = await self._active()
        return False if provider is None else await provider.reaches(x, y)

    async def on_screen(self, x: int, y: int) -> tuple[int, int] | None:
        _, provider = await self._active()
        return None if provider is None else await provider.on_screen(x, y)

    def close(self) -> None:
        for provider in self._atspi.values():
            provider.close()


__all__ = ["DesktopElements", "TerminalElements", "kind_of", "place"]
