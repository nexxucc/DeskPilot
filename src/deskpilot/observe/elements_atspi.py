"""On-screen elements of native GTK 4 and LibreOffice windows, read over AT-SPI.

AT-SPI gives no screen coordinates on Wayland, only window coordinates. Screen position = the window's
position from Hyprland + the element's window position + a per-toolkit correction (`OFFSETS`, measured with
clicks). Every call into the accessibility bus blocks, so it runs in worker threads with a timeout.
"""

from __future__ import annotations

import asyncio
import atexit
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path

import gi

gi.require_version("Atspi", "2.0")
from gi.repository import Atspi  # noqa: E402

from deskpilot.observe import hypr  # noqa: E402
from deskpilot.state import Element, Located, Rect  # noqa: E402

LIST_TIMEOUT_S = 0.5
WALK_BUDGET_S = 1.5  # a walk may outlast list(); its result is then served by the next call
STALE_AFTER_S = 3.0  # an older result, or one of another window, is not offered
LOCATE_TIMEOUT_S = 0.05
MAX_NODES = 1500  # nodes looked at per list: bounds the cost of a very large tree
MAX_ELEMENTS = 250
MAX_DEPTH = 40
MAX_CHILDREN = 400  # children looked at per node
MAX_CELLS = 60  # spreadsheet cells offered per list: a sheet has a million rows
GRID_COLS = 10
HUGE_TABLE = 5000  # a table with more rows than this is a sheet: never walked, read by position

# roles worth offering to the model, and what each one is for
CLICKABLE = {
    "push button", "toggle button", "check box", "radio button", "menu item", "check menu item",
    "radio menu item", "menu", "page tab", "link", "combo box", "list item", "table cell",
    "tree item", "icon", "spin button", "slider", "tool bar button", "button", "switch",
}  # fmt: skip
EDITABLE = {"text", "entry", "password text", "terminal", "paragraph", "document text", "spin button"}
WORKER_NICE = 10  # niceness added to the reading process
MAX_LABEL_CLIMB = 4  # levels above an unnamed editable node searched for a name
# a node of these roles is only useful when it has a name
NAME_REQUIRED = CLICKABLE
# containers whose own name repeats a child's
WRAPPERS = {"push button", "toggle button", "menu item", "list item", "page tab"}
BODY_ROLES = {"terminal", "paragraph", "document text"}  # an unnamed one of these is the content itself
PASSWORD = {"password text"}
# children of these are clipped to them
CLIPPING = {"scroll pane", "viewport", "frame", "dialog", "window"}

# (dx, dy) added to a window-coordinate position to get the screen position, by toolkit. Measured with clicks.
OFFSETS: dict[str, tuple[int, int]] = {"gtk4": (0, 0), "libreoffice": (0, 0)}


def toolkit(app_class: str) -> str:
    return "libreoffice" if app_class.lower().startswith("libreoffice") else "gtk4"


def _state(node, state: Atspi.StateType) -> bool:
    return node.get_state_set().contains(state)


def _fresh_node(node):
    """Forget what the library cached about this node: state and name are only kept up to date when something
    listens for events, so without this a read can be minutes old."""
    node.clear_cache()
    return node


@dataclass
class _Raw:
    node: Atspi.Accessible
    role: str
    name: str
    rect: tuple[int, int, int, int]  # window coordinates
    enabled: bool
    editable: bool
    path: str
    clip: tuple[int, int, int, int] = (0, 0, 1 << 15, 1 << 15)  # the part of the window a click can reach


def _extents(node) -> tuple[int, int, int, int] | None:
    comp = node.get_component_iface()
    if comp is None:
        return None
    e = comp.get_extents(Atspi.CoordType.WINDOW)
    return e.x, e.y, e.width, e.height


HOME = str(Path.home())


def clean(name: str) -> str:
    """The home directory becomes "~" (nothing leaves the machine with it), and "Home Home" becomes "Home"."""
    name = " ".join(name.replace(HOME, "~").split())
    half, odd = divmod(len(name) - 1, 2)
    if not odd and name[:half] == name[half + 1 :] and name[half] == " ":
        return name[:half]
    return name


def _label(node, role: str, fallback: bool = True) -> str:
    """What to call a node: its own name; for an editable one without a name, the nearest named
    ancestor; failing that, its role (or "" when `fallback` is False)."""
    name = _name(node)
    if name or role not in EDITABLE:
        return name
    parent = node
    for _ in range(MAX_LABEL_CLIMB):
        try:
            parent = parent.get_parent()
            if parent is None or parent.get_role_name() in CLIPPING:
                break
            if above := _name(parent):
                return above
        except Exception:  # noqa: BLE001
            break
    return role if fallback else ""


def _name(node) -> str:
    name = (node.get_name() or "").strip()
    if not name:
        try:
            name = (node.get_description() or "").strip()
        except Exception:  # noqa: BLE001
            name = ""
    return clean(name)


def _grid(table, clip: tuple[int, int, int, int], path: str) -> list[_Raw]:
    """The first visible cells of a sheet (A1.. by name), found by position, never by walking its children."""
    out: list[_Raw] = []
    te = _extents(table)
    if te is None:
        return out
    shown = intersect(te, clip)
    if shown[2] < 2 or shown[3] < 2:
        return out
    # the cell at the top-left corner of what is on screen, then its neighbours by row and column
    comp = table.get_component_iface()
    first = comp.get_accessible_at_point(shown[0] + 2, shown[1] + 2, Atspi.CoordType.WINDOW)
    if first is None:
        return out
    idx = first.get_index_in_parent()
    row0, col0 = Atspi.Table.get_row_at_index(table, idx), Atspi.Table.get_column_at_index(table, idx)
    rows, cols = Atspi.Table.get_n_rows(table), Atspi.Table.get_n_columns(table)
    for r in range(row0, min(rows, row0 + MAX_CELLS // GRID_COLS)):
        for c in range(col0, min(cols, col0 + GRID_COLS)):
            cell = Atspi.Table.get_accessible_at(table, r, c)
            if cell is None:
                continue
            _fresh_node(cell)
            rect = _extents(cell)
            name = _name(cell)
            if rect is None or not name:
                continue
            vis = intersect(rect, shown)
            if vis[2] > 1 and vis[3] > 1 and 4 * vis[2] * vis[3] >= rect[2] * rect[3]:
                enabled = _state(cell, Atspi.StateType.ENABLED) or _state(cell, Atspi.StateType.SENSITIVE)
                out.append(_Raw(cell, "table cell", name, vis, enabled, False, f"{path}/cell", shown))
    return out


def _is_sheet(node) -> bool:
    try:
        return Atspi.Table.get_n_rows(node) > HUGE_TABLE
    except Exception:  # noqa: BLE001
        return False


BARS = frozenset({"menu bar", "tool bar", "status bar"})


def _late(node) -> bool:
    try:
        return node.get_role_name() in BARS
    except Exception:  # noqa: BLE001
        return False


def _walk(root, limit_rect: tuple[int, int, int, int]) -> tuple[list[_Raw], bool]:
    """Visible, useful nodes under `root` and whether the time budget cut the walk short."""
    out: list[_Raw] = []
    seen = 0
    stop = time.monotonic() + WALK_BUDGET_S  # the thread cannot be cancelled: it ends itself

    def visit(node, depth: int, path: str, clip: tuple[int, int, int, int]) -> None:
        nonlocal seen
        if seen >= MAX_NODES or len(out) >= MAX_ELEMENTS or depth > MAX_DEPTH or time.monotonic() > stop:
            return
        seen += 1
        try:
            _fresh_node(node)
            if not _state(node, Atspi.StateType.SHOWING):
                return
            role = node.get_role_name()
            wanted = role in CLICKABLE or role in EDITABLE
            # name and place cost a round trip each: read them only where they are used
            rect = _extents(node) if wanted or role in CLIPPING else None
            name = ""
            if wanted:
                name = _label(node, role, fallback=False)
            elif role in WRAPPERS:
                name = _name(node)
            if not name and role in EDITABLE:
                # content (a document, a display in a scroll pane) or read-only text keeps its role as its
                # name; an unnamed field in the chrome (a cell address box) is not listed: nobody can tell
                # what it is for
                in_content = role in BODY_ROLES or "/document" in path or "/scroll pane" in path
                if in_content or not _state(node, Atspi.StateType.EDITABLE):
                    name = role
                else:
                    wanted = False
            here = f"{path}/{role}:{name}"
            if rect is not None and role in CLIPPING:
                clip = intersect(clip, rect)
            if rect is not None and wanted and role in (CLICKABLE | EDITABLE) and (name or role in EDITABLE):
                shown = intersect(rect, clip)  # only the part a click can reach
                if shown[2] > 1 and shown[3] > 1 and 4 * shown[2] * shown[3] >= rect[2] * rect[3]:
                    out.append(
                        _Raw(
                            node,
                            role,
                            name,
                            shown,
                            _state(node, Atspi.StateType.ENABLED) or _state(node, Atspi.StateType.SENSITIVE),
                            role in EDITABLE and _state(node, Atspi.StateType.EDITABLE),
                            here,
                            clip,
                        )  # fmt: skip
                    )
            if role == "table" and _is_sheet(node):
                out.extend(_grid(node, clip, here))
                return
            children = [node.get_child_at_index(i) for i in range(min(node.get_child_count(), MAX_CHILDREN))]
            # the content first, the bars last: a walk cut short by its budget must still have the cells
            late = [c for c in children if c is not None and _late(c)]
            for child in [c for c in children if c is not None and c not in late] + late:
                visit(child, depth + 1, here, clip)
        except Exception:  # noqa: BLE001  the app went away or answered badly: skip the branch
            return

    visit(root, 0, "", limit_rect)
    return dedupe(out), time.monotonic() > stop


def intersect(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x, y = max(a[0], b[0]), max(a[1], b[1])
    return x, y, max(0, min(a[0] + a[2], b[0] + b[2]) - x), max(0, min(a[1] + a[3], b[1] + b[3]) - y)


def dedupe(raws: list[_Raw]) -> list[_Raw]:
    """One target per place: a wrapper and the control inside it (same name, same rectangle) count once."""
    kept: list[_Raw] = []
    for raw in raws:
        twin = next(
            (k for k in kept if k.name == raw.name and _overlap(k.rect, raw.rect) > 0.8),
            None,
        )
        if twin is None:
            kept.append(raw)
        elif raw.role in WRAPPERS and twin.role not in WRAPPERS:
            kept[kept.index(twin)] = raw
    return kept


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    smaller = min(a[2] * a[3], b[2] * b[3])
    return ix * iy / smaller if smaller else 0.0


@dataclass(frozen=True)
class Placement:
    window: Rect  # whole window on screen
    blocked: bool  # something fullscreen hides it
    above: tuple[Rect, ...]  # floating windows or special workspaces that may be drawn over it
    focused: bool
    app: str
    address: str


def _workspace(ref: dict | None) -> str | None:
    return (ref or {}).get("address") or (ref or {}).get("name") or None


def place(clients: list, monitors: list, active: dict, pid: int, title: str | None) -> Placement | None:
    """None if no window of this process (and title, if given) is on a visible workspace."""
    overlays = {_workspace(m.get("specialWorkspace")) for m in monitors} - {None}
    shown = overlays | {_workspace(m["activeWorkspace"]) for m in monitors}
    visible = [c for c in clients if _workspace(c["workspace"]) in shown and not c.get("hidden")]
    mine = [c for c in visible if c["pid"] == pid and (title is None or c["title"].startswith(title))]
    if not mine:
        return None
    window = next((c for c in mine if c["address"] == active.get("address")), mine[0])
    scale = {m["id"]: m["scale"] for m in monitors}[window["monitor"]]
    others = [c for c in visible if c["address"] != window["address"]]
    here = _workspace(window["workspace"])
    special = overlays - {here}
    blocked = any(c.get("fullscreen") and _workspace(c["workspace"]) == here for c in others)
    above = tuple(
        Rect(*(round(v * scale) for v in (*c["at"], *c["size"])))
        for c in others
        if c.get("floating") or _workspace(c["workspace"]) in special
    )
    rect = Rect(*(round(v * scale) for v in (*window["at"], *window["size"])))
    return Placement(
        rect,
        blocked,
        above,
        active.get("address") == window["address"],
        window.get("class", ""),
        window["address"],
    )


def element_id(fp: str) -> str:
    """The id for a fingerprint: the same fingerprint gets the same id for the whole session."""
    return _IDS.setdefault(fp, f"a{len(_IDS) + 1}")


_IDS: dict[str, str] = {}  # fingerprint -> "a17", shared by all windows so ids stay unique in a session
_APPS: dict[
    int, Atspi.Accessible
] = {}  # pid -> application node; scanning the desktop touches every app, some are slow


def _app_of(pid: int):
    app = _APPS.get(pid)
    try:
        if app is not None and app.get_process_id() == pid:
            return app
    except Exception:  # noqa: BLE001
        pass
    _APPS.pop(pid, None)
    desktop = Atspi.get_desktop(0)
    for i in range(desktop.get_child_count()):
        node = desktop.get_child_at_index(i)
        try:
            if node is not None and node.get_process_id() == pid:
                _APPS[pid] = node
                return node
        except Exception:  # noqa: BLE001
            continue
    return None


def _find_frame(pid: int, title: str | None):
    app = _app_of(pid)
    if app is None:
        return None
    frames = [app.get_child_at_index(j) for j in range(app.get_child_count())]
    frames = [f for f in frames if f is not None and f.get_role_name() in ("frame", "dialog", "window")]
    if title is not None:
        match = [
            f
            for f in frames
            if title.startswith(f.get_name() or "\0") or (f.get_name() or "").startswith(title)
        ]
        frames = match  # never another window of the same process
    showing = [f for f in frames if _state(_fresh_node(f), Atspi.StateType.SHOWING)]
    return showing[0] if showing else (frames[0] if frames else None)


def _read_fresh(node) -> tuple[str, str, bool, bool, tuple[int, int, int, int] | None] | None:
    """(role, name, showing, enabled, rect) read from the app now."""
    try:
        _fresh_node(node)
        if _state(node, Atspi.StateType.DEFUNCT):
            return None
        return (
            (role := node.get_role_name()),
            _label(node, role),
            _state(node, Atspi.StateType.SHOWING),
            _state(node, Atspi.StateType.ENABLED) or _state(node, Atspi.StateType.SENSITIVE),
            _extents(node),
        )
    except Exception:  # noqa: BLE001
        return None


def _find_focus(pid: int, title: str | None):
    """The node that has the keyboard focus in the window (the selected cell in a sheet)."""
    frame = _find_frame(pid, title)
    if frame is None:
        return None
    stack = [frame]
    checked = 0
    stop = time.monotonic() + LIST_TIMEOUT_S  # the thread cannot be cancelled: it ends itself
    while stack and checked < MAX_NODES and time.monotonic() < stop:
        node = _fresh_node(stack.pop())
        checked += 1
        if _state(node, Atspi.StateType.FOCUSED):
            return node
        if node.get_role_name() == "table" and _is_sheet(node):
            try:  # the selected cell stands for the focus in a sheet
                cell = Atspi.Selection.get_selected_child(node, 0)
            except Exception:  # noqa: BLE001
                cell = None
            if cell is not None:
                return cell
            continue
        for i in range(min(node.get_child_count(), MAX_CHILDREN)):
            child = node.get_child_at_index(i)
            if child is not None and _state(child, Atspi.StateType.SHOWING):
                stack.append(child)
    return None


# --- the reads run in their own process -----------------------------------------------------------------
# A walk is hundreds of small calls. In the agent's process they compete for the interpreter lock with the
# screen watcher and the image work: measured, the same Calc walk takes 222 ms alone, about 2 s beside three
# busy threads, and about 0.4 s in a separate process. The process keeps the nodes; the agent holds tokens.

_NODES: dict[int, object] = {}  # in the worker: token -> accessible node
_TOKENS = [0]
_KEEP = 6000


def _store(node) -> int:
    _TOKENS[0] += 1
    _NODES[_TOKENS[0]] = node
    if len(_NODES) > _KEEP:
        for old in list(_NODES)[: _KEEP // 3]:
            del _NODES[old]
    return _TOKENS[0]


def _row(raw: _Raw) -> tuple:
    return (_store(raw.node), raw.role, raw.name, raw.rect, raw.enabled, raw.editable, raw.path, raw.clip)


def _handle(msg: tuple):
    kind = msg[0]
    if kind == "read":
        frame = _find_frame(msg[1], msg[2])
        if frame is None:
            return None
        e = _extents(frame)
        raws, cut = _walk(frame, e if e is not None else (0, 0, 1 << 14, 1 << 14))
        return [_row(r) for r in raws], cut
    if kind == "fresh":
        node = _NODES.get(msg[1])
        return None if node is None else _read_fresh(node)
    if kind == "focus":
        node = _find_focus(msg[1], msg[2])
        if node is None:
            return None
        rect = _extents(node)
        if rect is None:
            return None
        role = node.get_role_name()
        name = _label(node, role)
        return _row(_Raw(node, role, name, rect, True, role in EDITABLE, f"/{role}:{name}"))
    return None


def _serve(conn) -> None:
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        try:
            reply = _handle(msg)
        except Exception:  # noqa: BLE001  the app went away or answered badly
            reply = None
        try:
            conn.send(reply)
        except (OSError, ValueError):
            return


def _serve_all(conns) -> None:
    threads = [threading.Thread(target=_serve, args=(c,), daemon=True) for c in conns]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


CHANNELS = ("read", "fresh", "focus")  # one pipe each, so a lookup is never queued behind a walk
REPLY_WAIT_S = 10.0  # a worker that does not answer in this long is replaced


def multiprocessing_pipe() -> tuple[int, int]:
    a, b = socket.socketpair()
    return a.detach(), b.detach()


def _die_with_parent() -> None:
    """Ask the kernel to kill this process when its parent dies, even by SIGKILL."""
    import ctypes

    PR_SET_PDEATHSIG = 1
    ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)


def worker_main(fds: list[int]) -> None:
    """Entry point of the worker process: serve the pipes given by file descriptor."""
    _die_with_parent()
    os.nice(WORKER_NICE)  # reading the tree must never take the processor from the recogniser
    if os.getppid() == 1:  # the parent was already gone before the call above took effect
        return
    _serve_all([Connection(fd) for fd in fds])


class _Worker:
    def __init__(self) -> None:
        pairs = {name: multiprocessing_pipe() for name in CHANNELS}
        self._conns = {name: Connection(parent) for name, (parent, _) in pairs.items()}
        self._locks = {name: threading.Lock() for name in CHANNELS}
        children = [child for _, child in pairs.values()]
        code = f"from deskpilot.observe import elements_atspi as m; m.worker_main({children!r})"
        self._proc = subprocess.Popen(
            [sys.executable, "-c", code], pass_fds=children, stdin=subprocess.DEVNULL, close_fds=True
        )
        for fd in children:
            os.close(fd)

    def call(self, msg: tuple):
        name = msg[0]
        with self._locks[name]:
            conn = self._conns[name]
            conn.send(msg)
            if not conn.poll(REPLY_WAIT_S):
                self.stop()
                raise TimeoutError("accessibility worker did not answer")
            return conn.recv()

    def stop(self) -> None:
        global _WORKER
        if _WORKER is self:
            _WORKER = None
        if self._proc.poll() is None:
            self._proc.terminate()


_WORKER: _Worker | None = None
_WORKER_LOCK = threading.Lock()


def _call(msg: tuple):
    """Ask the worker process; start it on first use, and again if it died."""
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is None or _WORKER._proc.poll() is not None:
            _WORKER = _Worker()
        worker = _WORKER
    try:
        return worker.call(msg)
    except (EOFError, OSError):
        worker.stop()
        raise


def stop_worker() -> None:
    if _WORKER is not None:
        _WORKER.stop()


atexit.register(stop_worker)


class AtspiElements:
    """The `ElementProvider` for one native window: its process and, if there are several, its title."""

    def __init__(self, pid: int, title: str | None = None, app_class: str = "") -> None:
        self.pid = pid
        self.title = title
        self.kind = toolkit(app_class)
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="atspi")
        self._nodes: dict[str, Atspi.Accessible] = {}
        self._clips: dict[str, tuple[int, int, int, int]] = {}
        self._walking: asyncio.Future | None = None  # the one walk in progress
        self._last: tuple[float, object, list[_Raw], str] | None = None  # when, frame, result, window address
        self._walk_address = ""

    # --- plumbing ---

    async def _in_thread(self, fn, limit_s: float):
        return await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(self._pool, fn), limit_s)

    async def _placement(self) -> Placement | None:
        clients, monitors, active = await asyncio.gather(
            hypr.query("clients"), hypr.query("monitors"), hypr.query("activewindow")
        )
        return place(clients, monitors, active, self.pid, self.title)

    def _origin(self, p: Placement) -> tuple[int, int]:
        dx, dy = OFFSETS[self.kind]
        return p.window.x + dx, p.window.y + dy

    def _hidden(self, x: int, y: int, p: Placement) -> bool:
        return p.blocked or any(o.x <= x < o.x + o.w and o.y <= y < o.y + o.h for o in p.above)

    def _element(self, raw: _Raw, p: Placement) -> Element:
        ox, oy = self._origin(p)
        x, y, w, h = raw.rect
        fp = "|".join(("atspi", p.app, p.address, raw.role, raw.name, raw.path))
        ident = element_id(fp)
        self._nodes[ident] = raw.node
        self._clips[ident] = raw.clip
        return Element(
            ident,
            fp,
            "atspi",
            raw.role,
            raw.name,
            Rect(ox + x, oy + y, w, h),
            raw.enabled,
            raw.editable,
            p.address,
        )

    def _walked(self, fut: asyncio.Future) -> None:
        try:
            read = fut.result()
        except Exception:  # noqa: BLE001
            return
        # a walk cut short by its budget is partial: it is never offered as the last finished walk
        self._last = (
            None if read is None or read[2] else (time.monotonic(), read[0], read[1], self._walk_address)
        )

    def _read(self) -> tuple[None, list[_Raw], bool] | None:
        reply = _call(("read", self.pid, self.title))
        if reply is None:
            return None
        rows, cut = reply
        return None, [_Raw(*row) for row in rows], cut

    # --- ElementProvider ---

    async def list(self) -> tuple[Element, ...]:
        """Visible, named, clickable elements. Empty if the window is hidden or has no tree."""
        placement = await self._placement()
        if placement is None or placement.blocked:
            return ()
        if self._walking is None or self._walking.done():
            self._walk_address = placement.address
            self._walking = asyncio.get_running_loop().run_in_executor(self._pool, self._read)
            self._walking.add_done_callback(self._walked)
        await asyncio.wait({self._walking}, timeout=LIST_TIMEOUT_S)
        # a walk still running (the machine is busy) must not leave the agent blind: offer the last result
        last = self._last
        if last is None or time.monotonic() - last[0] > STALE_AFTER_S or last[3] != placement.address:
            return ()
        _, _, raws, _ = last
        els = (self._element(r, placement) for r in raws if r.role not in PASSWORD)
        return tuple(
            e for e in els if not self._hidden(e.rect.x + e.rect.w // 2, e.rect.y + e.rect.h // 2, placement)
        )

    async def locate(self, el: Element) -> Located:
        node = self._nodes.get(el.id)
        if node is None:
            return Located("gone", None)
        try:
            fresh = await self._in_thread(lambda: _call(("fresh", node)), LOCATE_TIMEOUT_S)
        except (TimeoutError, Exception):  # noqa: BLE001
            return Located("gone", None)
        if fresh is None:
            return Located("gone", None)
        role, name, showing, enabled, rect = fresh
        if (role, name) != (el.role, el.name) or rect is None or not showing:
            return Located("gone", None)
        if not enabled:
            return Located("disabled", None)
        placement = await self._placement()
        if placement is None:
            return Located("covered", None)
        ox, oy = self._origin(placement)
        shown = intersect(rect, self._clips[el.id])
        if 4 * shown[2] * shown[3] < rect[2] * rect[3] or shown[2] < 2 or shown[3] < 2:
            return Located("covered", None)  # scrolled out of view
        now = Rect(ox + shown[0], oy + shown[1], shown[2], shown[3])
        if self._hidden(now.x + now.w // 2, now.y + now.h // 2, placement):
            return Located("covered", None)
        return Located("same" if now == el.rect else "moved", now)

    async def focused(self) -> Element | None:
        placement = await self._placement()
        if placement is None or not placement.focused:
            return None

        try:
            row = await self._in_thread(lambda: _call(("focus", self.pid, self.title)), LIST_TIMEOUT_S)
        except (TimeoutError, Exception):  # noqa: BLE001
            return None
        if row is None:
            return None
        raw = _Raw(*row)
        return self._element(raw, placement)

    async def reaches(self, x: int, y: int) -> bool:
        p = await self._placement()
        if p is None:
            return False
        w = p.window
        return w.x <= x < w.x + w.w and w.y <= y < w.y + w.h and not self._hidden(x, y, p)

    async def on_screen(self, x: int, y: int) -> tuple[int, int] | None:
        p = await self._placement()
        if p is None:
            return None
        point = (p.window.x + x, p.window.y + y)
        w = p.window
        inside = w.x <= point[0] < w.x + w.w and w.y <= point[1] < w.y + w.h
        return point if inside and not self._hidden(*point, p) else None

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def now_ms() -> float:
    return time.perf_counter() * 1000
