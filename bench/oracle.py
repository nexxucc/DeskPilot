"""A stand-in for the model in end-to-end checks: the ideal answer, read off the request's element list.

It tests the wiring between capture, scheduler, executor and page. It says nothing about the model.
"""

import json
import re

from bench.scenes import tasks
from deskpilot.state import normalise

_LINE = re.compile(r'^([ea]\d+) (\S+) ("(?:[^"\\]|\\.)*") ', re.MULTILINE)


class Oracle:
    def __init__(self) -> None:
        self.seed = 0  # the current run's page seed

    def __call__(self, key: tuple[str, int, str], context: str) -> str | None:
        task, _, instruction = key
        said = instruction.removeprefix("instruction ")
        if task not in tasks.TASKS:
            return None
        sentences = [normalise(s) for s in tasks.TASKS[task].utterances]
        if len(sentences) > 1 and said == " ".join(sentences):  # heard as one utterance
            if sentences[-1] == normalise(tasks.CANCEL):
                return "none"
            said = sentences[-1]
        if said not in sentences:
            return None
        seen = [(ident, role, json.loads(name)) for ident, role, name in _LINE.findall(context)]

        def find(role: str, name: str | None = None) -> str | None:
            return next((i for i, r, n in seen if r == role and name in (None, n)), None)

        def click(ident: str | None, otherwise: str = "wait", end: bool = True) -> str:
            if ident is None:
                return otherwise
            return f"click {ident}\ndone" if end else f"click {ident}"

        if said == "scroll down":
            return "scroll down\ndone"
        if said == "scroll up":
            return "scroll up\ndone"
        if task == "dismiss":
            return click(find("button", "Close"))
        if task == "link":
            return click(find("link", "Read the full report"))
        if task == "vanished":
            return click(find("link", "Read the full report"), otherwise="none")
        if task == "flights":
            box = find("searchbox")
            return f'type {box} "flights to London"\nkey enter\ndone' if box else "wait"
        if task == "latest-post":
            posts = tasks._post_dates(tasks._rng(task, self.seed))
            title = posts[tasks._latest_post(tasks._rng(task, self.seed)) - 1][0]
            link = find("link", title)
            return click(link) if link else click(find("button", "Posts"), end=False)
        if task == "reduced-motion":
            box = find("checkbox", "Reduced motion")
            return click(box) if box else click(find("button", "Accessibility"), end=False)
        return click(find("link"))  # the first result
