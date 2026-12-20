"""The virtual pointer and keyboard, the user-takeover signal, and opening apps and pages.

Key codes assume a US keyboard layout.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from urllib.parse import urlsplit

import evdev
from evdev import AbsInfo, InputDevice, UInput
from evdev import ecodes as E

from deskpilot.observe import hypr

NAME_PREFIX = "deskpilot"
RESCAN_S = 2.0
KILL_WITHIN_S = 1.0

_PLAIN = {
    " ": "SPACE", "-": "MINUS", "=": "EQUAL", "[": "LEFTBRACE", "]": "RIGHTBRACE", ";": "SEMICOLON",
    "'": "APOSTROPHE", "`": "GRAVE", "\\": "BACKSLASH", ",": "COMMA", ".": "DOT", "/": "SLASH",
    "\n": "ENTER", "\t": "TAB",
}  # fmt: skip
_SHIFTED = dict(zip('~!@#$%^&*()_+{}|:"<>?', "`1234567890-=[]\\;',./", strict=True))
_NAMES = {
    "ctrl": "LEFTCTRL", "control": "LEFTCTRL", "shift": "LEFTSHIFT", "alt": "LEFTALT",
    "super": "LEFTMETA", "meta": "LEFTMETA", "win": "LEFTMETA", "enter": "ENTER", "return": "ENTER",
    "esc": "ESC", "escape": "ESC", "tab": "TAB", "space": "SPACE", "backspace": "BACKSPACE",
    "delete": "DELETE", "del": "DELETE", "insert": "INSERT", "up": "UP", "down": "DOWN",
    "left": "LEFT", "right": "RIGHT", "home": "HOME", "end": "END", "pageup": "PAGEUP",
    "pagedown": "PAGEDOWN", "kp_enter": "KPENTER", "kp_delete": "KPDOT", "plus": "EQUAL",
    "minus": "MINUS", **{f"f{n}": f"F{n}" for n in range(1, 13)},
}  # fmt: skip
_BUTTONS = {"left": E.BTN_LEFT, "right": E.BTN_RIGHT, "middle": E.BTN_MIDDLE}


def _code(name: str) -> int:
    return E.ecodes[f"KEY_{name}"]


def char_keys(char: str) -> tuple[int, bool]:
    """(key code, needs shift) for one character. Raises ValueError for what a US keyboard has not."""
    shift = char.isascii() and (char.isupper() or char in _SHIFTED)
    base = _SHIFTED.get(char, char.lower())
    if base in _PLAIN:
        return _code(_PLAIN[base]), shift
    if base.isascii() and base.isalnum():
        return _code(base.upper()), shift
    raise ValueError("character cannot be typed on a US keyboard")


def combo_keys(combo: str) -> list[int]:
    """ "ctrl+shift+t" -> key codes in pressing order."""
    codes = []
    for part in combo.lower().split("+"):
        if part in _NAMES:
            codes.append(_code(_NAMES[part]))
        else:
            if len(part) != 1:
                raise ValueError("unknown key")
            code, shift = char_keys(part)
            if shift:
                codes.append(E.KEY_LEFTSHIFT)
            codes.append(code)
    return codes


class UnsupportedScreen(RuntimeError):
    """A screen layout on which a click could land somewhere else than intended."""


async def screen_size(query: Callable[[str], Awaitable] = hypr.query) -> tuple[int, int]:
    """Size of the one screen, for `UInputDevice`. Positions are only right on a single unscaled,
    unrotated monitor at the origin, so anything else is refused."""
    monitors = await query("monitors")
    if len(monitors) != 1:
        raise UnsupportedScreen(f"exactly one monitor is supported, found {len(monitors)}")
    monitor = monitors[0]
    if monitor["scale"] != 1:
        raise UnsupportedScreen(f"only scale 1 is supported, the monitor has {monitor['scale']}")
    if monitor.get("transform") or monitor.get("x") or monitor.get("y"):
        raise UnsupportedScreen("a rotated or offset monitor is not supported")
    return monitor["width"], monitor["height"]


class UInputDevice:
    """Implements `state.InputDevice`."""

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        pointer: UInput | None = None,
        keyboard: UInput | None = None,
        key_delay_s: float = 0.001,
        query: Callable[[str], Awaitable] = hypr.query,
    ) -> None:
        self.query = query
        self.width, self.height = width, height
        self.key_delay_s = key_delay_s
        # BTN_MIDDLE matters: without it libinput emulates one and holds every press for up to 50 ms
        self._pointer = pointer or UInput(
            {
                E.EV_KEY: list(_BUTTONS.values()),
                E.EV_REL: [E.REL_WHEEL, E.REL_HWHEEL],
                E.EV_ABS: [
                    (E.ABS_X, AbsInfo(0, 0, width - 1, 0, 0, 0)),
                    (E.ABS_Y, AbsInfo(0, 0, height - 1, 0, 0, 0)),
                ],
            },
            name=f"{NAME_PREFIX}-pointer",
        )
        self._keyboard = keyboard or UInput(
            {E.EV_KEY: list(range(E.KEY_ESC, E.KEY_MICMUTE + 1))}, name=f"{NAME_PREFIX}-keyboard"
        )

    async def position(self) -> tuple[int, int] | None:
        """Where the pointer is now, in screen pixels, wherever the user or this device left it."""
        try:
            at, monitors = await asyncio.gather(self.query("cursorpos"), self.query("monitors"))
            scale = monitors[0]["scale"]
            return round(at["x"] * scale), round(at["y"] * scale)
        except Exception:  # unknown
            return None

    async def move(self, x: int, y: int) -> None:
        x = min(max(x, 0), self.width - 1)
        y = min(max(y, 0), self.height - 1)
        # The kernel drops an axis value equal to the last one this device sent, even if the user
        # has moved the pointer since. A neighbouring point first makes the real one count.
        for px, py in ((x ^ 1, y ^ 1), (x, y)):
            self._pointer.write(E.EV_ABS, E.ABS_X, px)
            self._pointer.write(E.EV_ABS, E.ABS_Y, py)
            self._pointer.syn()

    @staticmethod
    def _press(device: UInput, code: int, down: bool) -> None:
        device.write(E.EV_KEY, code, int(down))
        device.syn()

    async def click(self, button: str = "left") -> None:
        code = _BUTTONS[button]
        self._press(self._pointer, code, True)
        try:
            await asyncio.sleep(0.01)
        finally:
            self._press(self._pointer, code, False)

    async def scroll(self, dx: int, dy: int) -> None:
        """In wheel notches, down and right positive."""
        if dx:
            self._pointer.write(E.EV_REL, E.REL_HWHEEL, dx)
        if dy:
            self._pointer.write(E.EV_REL, E.REL_WHEEL, -dy)
        self._pointer.syn()

    async def _chord(self, codes: Sequence[int]) -> None:
        down = []
        try:
            for code in codes:
                self._press(self._keyboard, code, True)
                down.append(code)
            await asyncio.sleep(self.key_delay_s)
        finally:
            for code in reversed(down):
                self._press(self._keyboard, code, False)

    async def key(self, combo: str) -> None:
        await self._chord(combo_keys(combo))

    async def text(self, text: str) -> None:
        keys = [char_keys(c) for c in text]  # all or nothing: fail before the first key
        for code, shift in keys:
            await self._chord([E.KEY_LEFTSHIFT, code] if shift else [code])

    def close(self) -> None:
        self._pointer.close()
        self._keyboard.close()


def _is_user_device(device: InputDevice) -> bool:
    if device.name.startswith(NAME_PREFIX):
        return False
    capabilities = device.capabilities()
    keys = capabilities.get(E.EV_KEY, [])
    return E.EV_REL in capabilities or E.EV_ABS in capabilities and E.BTN_TOUCH in keys or E.KEY_A in keys


class TakeoverMonitor:
    """Watches the physical pointer and keyboard. Implements the executor's `Takeover`.

    `on_kill` is the kill switch: Escape pressed twice on a physical keyboard. It runs on the event loop,
    independent of the model and of speech. `on_escape` is told of every Escape press, with the seconds
    since the one before (None for the first), so that a test can show what was seen.
    """

    def __init__(self, on_kill: Callable[[], None] | None = None) -> None:
        self.on_kill = on_kill
        self.on_escape: Callable[[float | None], None] | None = None
        self._pressed_at: float | None = None
        self._escape_at = float("-inf")
        self._devices: dict[str, InputDevice] = {}
        self._skipped: set[str] = set()  # paths already seen to be something else
        self._last_ns: int | None = None
        self._rescan: asyncio.Task | None = None

    def start(self) -> None:
        self._scan()
        if not self._devices:
            raise RuntimeError("no readable input device: the user could not take over")
        self._rescan = asyncio.create_task(self._watch_hotplug())

    async def _watch_hotplug(self) -> None:
        while True:
            await asyncio.sleep(RESCAN_S)
            self._scan()

    def _scan(self) -> None:
        paths = evdev.list_devices()
        self._skipped &= set(paths)  # a path can be reused after unplugging
        for path in paths:
            if path in self._devices or path in self._skipped:
                continue
            try:
                device = InputDevice(path)
            except OSError:
                continue
            if not _is_user_device(device):
                self._skipped.add(path)
                device.close()
                continue
            self._devices[path] = device
            asyncio.get_running_loop().add_reader(device.fd, self._drain, path)

    def _drain(self, path: str) -> None:
        device = self._devices[path]
        try:
            while (event := device.read_one()) is not None:
                if event.type in (E.EV_KEY, E.EV_REL, E.EV_ABS):
                    self._last_ns = time.monotonic_ns()
                if event.type == E.EV_KEY and event.code == E.KEY_ESC and event.value == 1:
                    self._escape(event.timestamp())
        except OSError:  # unplugged
            self._drop(path)

    def _escape(self, at: float) -> None:
        if self.on_escape is not None:
            self.on_escape(None if self._pressed_at is None else at - self._pressed_at)
        self._pressed_at = at
        if at - self._escape_at <= KILL_WITHIN_S:
            self._escape_at = float("-inf")  # a third press does not fire again
            if self.on_kill is not None:
                self.on_kill()
        else:
            self._escape_at = at

    def _drop(self, path: str) -> None:
        device = self._devices.pop(path)
        asyncio.get_running_loop().remove_reader(device.fd)
        device.close()

    def last_input_ns(self) -> int | None:
        for path in list(self._devices):  # do not wait for the loop to get to queued events
            self._drain(path)
        return self._last_ns

    def close(self) -> None:
        if self._rescan is not None:
            self._rescan.cancel()
        for path in list(self._devices):
            self._drop(path)


class Opener:
    """Opens allow-listed apps and web pages. Implements the executor's `Opener`."""

    def __init__(
        self,
        navigate: Callable[[str], Awaitable[None]],
        apps: Mapping[str, Sequence[str]] | None = None,
        schemes: tuple[str, ...] = ("http", "https"),
    ) -> None:
        self.navigate = navigate
        self.apps = {name.lower(): tuple(argv) for name, argv in (apps or {}).items()}
        self.schemes = schemes  # "file" is for local test pages only: it can show private files

    async def open_app(self, name: str) -> None:
        argv = self.apps.get(name.strip().lower())
        if argv is None:
            raise ValueError("app is not on the allow list")
        await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )

    async def goto(self, url: str) -> None:
        if "://" not in url:
            url = "https://" + url
        if urlsplit(url).scheme.lower() not in self.schemes:
            raise ValueError("this kind of address is not allowed")
        await self.navigate(url)
