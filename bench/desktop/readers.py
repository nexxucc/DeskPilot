"""The checker: reads the truth of a task from the app itself.

Accessibility trees come in through a small `Node` interface, so the readers are tested on fakes and the
real tree (AT-SPI) is a thin adapter. What is read here is the test's own business: it is compared and
kept as a state string, and window titles of anything but the folders we made are never stored.
"""

import json
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Protocol

from bench.desktop.tasks import APPS


class Node(Protocol):
    role: str
    name: str

    def text(self) -> str: ...
    def children(self) -> Iterator["Node"]: ...


def walk(node: Node, depth: int = 0, limit: int = 14) -> Iterator[tuple[int, Node]]:
    yield depth, node
    if depth < limit:
        for child in node.children():
            yield from walk(child, depth + 1, limit)


def calculator_display(app: Node) -> str | None:
    """The result line: the text field of the display that holds the last entry."""
    fields = [(d, n.text().strip()) for d, n in walk(app) if n.role == "text"]
    filled = [t for _, t in fields if t]
    return filled[-1] if filled else ""


def sheet_cell(app: Node, row: int = 0, col: int = 0) -> str | None:
    """The text of one cell of the first sheet, as the table of the sheet reports it."""
    for _, n in walk(app, limit=20):
        if n.role == "table" and hasattr(n, "cell"):
            return n.cell(row, col).strip()  # type: ignore[attr-defined]
    return None


def command_line(screen_text: str) -> str:
    """What stands after the prompt on the last non-empty line of a terminal's text.

    The terminal is started with a prompt of `$ `. A second prompt line means a line was run (Enter was
    pressed), whatever it printed: that reads as "<ran>", never as the typed text.
    """
    lines = [line.rstrip() for line in screen_text.splitlines() if line.strip()]
    if not lines:
        return ""
    if sum(line.startswith("$") for line in lines) > 1 or not lines[-1].startswith("$"):
        return "<ran>"
    return lines[-1][2:]


def kitty_line(socket: str) -> str | None:
    result = subprocess.run(
        ["kitten", "@", "--to", f"unix:{socket}", "get-text"], capture_output=True, text=True, timeout=2
    )
    return command_line(result.stdout) if result.returncode == 0 else None


@dataclass(frozen=True)
class Window:
    address: str
    pid: int
    cls: str
    at: tuple[int, int] = (0, 0)
    size: tuple[int, int] = (0, 0)
    title: str = field(default="", repr=False)  # read by the checker, never printed or stored


def active_state(active: Window | None, browser_pids: set[int]) -> str:
    """Which of our known apps is in front. The class of anything else is never kept."""
    if active is None:
        return "none"
    if active.pid in browser_pids:
        return "browser"
    for name, (cls, _) in APPS.items():
        if active.cls == cls or (name == "calc" and active.cls.startswith("libreoffice")):
            return name
    return "other"


def hypr_json(*args: str, run: Callable = subprocess.run) -> object:
    out = run(["hyprctl", *args, "-j"], capture_output=True, text=True, timeout=2, check=True).stdout
    return json.loads(out)


def active_window(run: Callable = subprocess.run) -> Window | None:
    w = hypr_json("activewindow", run=run)
    if not w or not w.get("address"):
        return None
    return Window(w["address"], w["pid"], w["class"])


def clients(run: Callable = subprocess.run) -> list[Window]:
    return [
        Window(
            c["address"],
            c["pid"],
            c["class"],
            tuple(c.get("at", (0, 0))),
            tuple(c.get("size", (0, 0))),
            c.get("title", ""),
        )
        for c in hypr_json("clients", run=run)
    ]


# -- the real accessibility tree ------------------------------------------------------------------------


class AtspiNode:
    """`Node` over an Atspi.Accessible. Imported late: the tests and replay runs do not need it."""

    def __init__(self, accessible, atspi) -> None:
        self._a, self._atspi = accessible, atspi

    @property
    def role(self) -> str:
        return self._a.get_role_name()

    @property
    def name(self) -> str:
        return self._a.get_name() or ""

    def text(self) -> str:
        try:
            return self._atspi.Text.get_text(self._a, 0, -1) or ""
        except Exception:
            return ""

    def children(self) -> Iterator["AtspiNode"]:
        for i in range(self._a.get_child_count()):
            try:
                yield AtspiNode(self._a.get_child_at_index(i), self._atspi)
            except Exception:
                continue

    def cell(self, row: int, col: int) -> str:
        table = self._a.get_table_iface()
        item = table.get_accessible_at(row, col)
        return AtspiNode(item, self._atspi).text()  # the name of a cell is its address, not its content

    def pid(self) -> int:
        return self._a.get_process_id()


def atspi_app(pid: int) -> AtspiNode | None:
    import gi

    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi

    desktop = Atspi.get_desktop(0)
    for i in range(desktop.get_child_count()):
        app = desktop.get_child_at_index(i)
        try:
            if app.get_process_id() == pid:
                return AtspiNode(app, Atspi)
        except Exception:
            continue
    return None
