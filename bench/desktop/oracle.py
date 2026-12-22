"""A stand-in for the model on the desktop tasks: the ideal answer, read off the request's element list.

It tests the wiring between capture, scheduler, executor and the apps. It says nothing about the model.
"""

import json
import re

from bench.desktop import tasks
from deskpilot.state import normalise

_LINE = re.compile(r'^([a-z][0-9a-z]*) (\S+(?: \S+)*?) ("(?:[^"\\]|\\.)*")', re.MULTILINE)

# What the Calculator may call its keys.
_KEYS = {
    "×": ("×", "multiply", "times"),
    "+": ("+", "plus", "add", "Add"),
    "=": ("=", "equals", "Equals"),
}


def _seen(context: str) -> list[tuple[str, str, str]]:
    return [(i, r, json.loads(n)) for i, r, n in _LINE.findall(context)]


def _named(seen, *names: str) -> str | None:
    wanted = {n.lower() for n in names}
    return next((i for i, _, n in seen if n.strip().lower() in wanted), None)


def _missing(task: str, seen) -> str:
    """A target the answer needs is not listed: that is a fault of the rehearsal, never a 'wait'."""
    names = ", ".join(f"{r} {n!r}" for _, r, n in seen[:30])
    raise LookupError(f"{task}: the target is not in the list: {names}")  # noqa


def _done(context: str) -> int:
    """How many clicks the request says were made: a click listed as "(not done: ...)" was refused."""
    tail = context.partition("Already done:")[2]
    return sum(1 for line in tail.splitlines() if line.startswith("click") and "(not done" not in line)


def _keys(seen, expression: str, done: int = 0) -> str | None:
    """Clicks that enter `expression` and press equals, from the key after `done` clicks."""
    lines = []
    for ch in (expression + "=")[done:]:
        ident = _named(seen, *_KEYS.get(ch, (ch,)))
        if ident is None:
            return None
        lines.append(f"click {ident}")
    return "\n".join(lines + ["done"])


def _picture_keys(task: str, goal: str, expression: str, seen, shown) -> str:
    display, covered = shown
    if display == goal:
        return "done"
    if covered:
        return "wait"  # something lies over the calculator: look again later
    typed = display or ""
    full = expression + "="
    if not full.startswith(typed):
        return _missing(task, seen)
    keys = _keys(seen, expression, len(typed))
    return keys.removesuffix("\ndone") if keys else _missing(task, seen)  # the picture says when it is done


class DesktopOracle:
    """Raises (the server then drops the connection) when a target is missing; `errors` keeps the reasons."""

    def __init__(self, screen=None) -> None:
        self.errors: list[str] = []
        self.screen = screen  # () -> (state of the front app, covered) | None: what the picture shows

    def __call__(self, key: tuple[str, int, str], context: str) -> str | None:
        try:
            return self.answer(key, context)
        except LookupError as error:
            self.errors.append(f"{error} | context: {context[:600]!r}")
            raise

    def answer(self, key: tuple[str, int, str], context: str) -> str | None:
        task, _, instruction = key
        said = instruction.removeprefix("instruction ")
        spec = tasks.TASKS.get(task)
        if spec is None or said not in [normalise(u) for u in spec.utterances]:
            return None
        seen = _seen(context)
        if task in ("calc-times", "calc-covered"):
            expression = "12×9" if task == "calc-times" else "7+5"
            shown = self.screen() if self.screen else None
            if shown is not None:  # reads the picture like the model
                return _picture_keys(task, spec.goal, expression, seen, shown)
            keys = _keys(seen, expression, _done(context))
            return keys if keys else _missing(task, seen)
        if task in ("files-open", "files-moved"):
            goal = spec.goal
            for name in (goal, "Projects"):
                ident = next((i for i, _, n in seen if n.split(".")[0] == name), None)
                if ident:
                    return f"dblclick {ident}" + ("\ndone" if name == goal else "")
            if not any(r == "table cell" for _, r, _ in seen):
                return "wait"  # the folder is still loading
            return _missing(task, seen)
        if task == "calc-cell":
            cell = _named(seen, "A1")
            return f'type {cell} "42"\nkey enter\ndone' if cell else _missing(task, seen)
        if task == "kitty-type":
            term = next((i for i, r, _ in seen if r == "terminal"), None)
            return f'type {term} "hello world"\ndone' if term else _missing(task, seen)
        if task == "open-calculator":
            return 'open "calculator"\ndone'
        if task == "switch-back":
            return 'open "browser"\ndone'
        return None
