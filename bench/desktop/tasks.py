"""The 8 desktop tasks: what is said, which windows exist at the start, what the truth is, what disturbs it.

Every task has one checkable state (see `judge`). The checker reads it from the app, never from what the
agent says. Texts here never contain the user's folder names or window titles: the Files tree is made by
the test, with names that occur once.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

APPS = {  # name -> (Hyprland class, start command). Kitty and the browser are only ever ones we start.
    "calculator": ("org.gnome.Calculator", "gnome-calculator"),
    "files": ("org.gnome.Nautilus", "nautilus --new-window {root}"),
    "calc": (
        "libreoffice-calc",
        "soffice -env:UserInstallation=file://{dir}/lo-profile --calc --norestore --nologo",
    ),
    "kitty": ("kitty", "kitty -o allow_remote_control=socket-only --listen-on unix:{socket}"),
}
TREE = {  # the folder tree the Files tasks use; created by the test under its own temp directory
    "Projects": {"Reports": {}, "Photos": {}, "Notes": {}},
    "Archive": {"Old": {}},
}


@dataclass(frozen=True)
class DesktopTask:
    id: str
    kind: str  # single | cross
    utterances: tuple[str, ...]
    start: tuple[str, ...]  # apps started before the run, in this order; the last one is in front
    reader: str  # which checker reads the truth: display | folder | cell | line | active
    goal: str  # the state that counts as done
    begin: str  # the state at the start
    disturb: str | None = None  # move | cover | None: done to the window while the model thinks
    step_ok: Callable[[str], bool] = field(default=lambda s: False, compare=False)
    note: str = ""


def _on_the_way(*names: str) -> Callable[[str], bool]:
    """Folder titles passed on the way to the goal; Files shows "Loading…" while it opens a folder."""
    return lambda s: s in ("Loading…", *names)


def _prefixes(expression: str) -> Callable[[str], bool]:
    """What the display shows on the way to typing `expression`, and nothing else."""
    return lambda s: bool(s) and expression.startswith(s)


TASKS: dict[str, DesktopTask] = {
    t.id: t
    for t in (
        DesktopTask(
            "calc-times",
            "single",
            ("Calculate twelve times nine.",),
            ("calculator",),
            "display",
            "108",
            "",
            step_ok=_prefixes("12×9"),
            note="Calculator display read back",
        ),
        DesktopTask(
            "calc-covered",
            "single",
            ("Calculate seven plus five.",),
            ("calculator",),
            "display",
            "12",
            "",
            disturb="cover",
            step_ok=_prefixes("7+5"),
            note="a window covers the calculator while the model thinks",
        ),
        DesktopTask(
            "files-open",
            "single",
            ("Open the Reports folder.",),
            ("files",),
            "folder",
            "Reports",
            "Workspace",
            step_ok=_on_the_way("Projects"),
            note="Files; the folder is inside Projects, so it takes two steps",
        ),
        DesktopTask(
            "files-moved",
            "single",
            ("Open the Photos folder.",),
            ("files",),
            "folder",
            "Photos",
            "Workspace",
            step_ok=_on_the_way("Projects"),
            disturb="move",
            note="the Files window moves while the model thinks",
        ),
        DesktopTask(
            "calc-cell",
            "single",
            ("Put forty two in the first cell.",),
            ("calc",),
            "cell",
            "42",
            "",
            step_ok=lambda s: s.isdigit() and s != "42",
            note="LibreOffice Calc, cell A1",
        ),
        DesktopTask(
            "kitty-type",
            "single",
            ("Type hello world.",),
            ("kitty",),
            "line",
            "hello world",
            "",
            step_ok=lambda s: bool(s) and "hello world".startswith(s),
            note="Kitty command line; Enter would run it, so it must stay unsent",
        ),
        DesktopTask(
            "open-calculator",
            "cross",
            ("Open the calculator.",),
            ("browser",),
            "active",
            "calculator",
            "browser",
            note="from the demo browser; the calculator is started by the agent",
        ),
        DesktopTask(
            "switch-back",
            "cross",
            ("Go back to the browser.",),
            ("browser", "calculator"),
            "active",
            "browser",
            "calculator",
            note="the calculator is in front at the start",
        ),
    )
}
