"""The 12 benchmark tasks: what is said, what the page shows, and how the received events are scored.

Every utterance is the text of a sentence that has recorded takes in the voice-command set. Page content
depends only on (task id, seed). Elements carry a neutral `data-k` key that is used for scoring only.
"""

import random
from collections.abc import Callable
from dataclasses import dataclass
from html import escape

CANCEL = "Cancel that request now."
JOIN_GAP_MS = 400  # silence between the two sentences of a correction task
SHORT_GAP_MS = 150  # second case, reported apart: heard as one utterance
OVERLAY_CLEAR_MS = 1500


@dataclass(frozen=True)
class Task:
    id: str
    kind: str  # single | multi | changing | correction
    utterances: tuple[str, ...]
    render: Callable[[random.Random], str]
    score: Callable[[list[dict], random.Random], dict]
    mutation: str | None = None  # page change the runner triggers during inference
    # Trace events that must exist before success counts. For tasks where doing nothing is right,
    # the page alone cannot tell a correct agent from a deaf or crashed one.
    requires_engagement: tuple[str, ...] = ()
    types_text: bool = False  # the task asks for typed text and Enter
    space_ok: bool = False  # space is a legitimate way to do it (scroll, toggle)
    met_when_said: bool = False  # nothing is left to do from the end of the speech on


_TOPICS = ["harbour", "orchard", "glacier", "lantern", "meadow", "quarry", "canyon", "lighthouse", "vineyard"]
_ANGLES = ["a field guide", "what changed this year", "a short history", "notes from a visit", "the basics"]
_WORDS = "the a of river stone path quiet early light small long open north season local work map".split()


def _titles(rng: random.Random, n: int) -> list[str]:
    return [f"The {t}: {rng.choice(_ANGLES)}" for t in rng.sample(_TOPICS, n)]


def _para(rng: random.Random, words: int = 45) -> str:
    return " ".join(rng.choice(_WORDS) for _ in range(words)).capitalize() + "."


def _btn(key: str, label: str, attrs: str = "") -> str:
    return f'<button data-k="{key}" {attrs}>{escape(label)}</button>'


# -- page bodies ---------------------------------------------------------------------------------------


def _results(rng: random.Random) -> str:
    items = "".join(
        f'<li class="result"><a href="#" data-k="result-{i}">{escape(t)}</a><p>{_para(rng, 18)}</p></li>'
        for i, t in enumerate(_titles(rng, 5), 1)
    )
    return f'<header><h1>Search results</h1></header><div id="slot"></div><ol id="results">{items}</ol>'


def _popup(rng: random.Random) -> str:
    article = "".join(f"<p>{_para(rng)}</p>" for _ in range(5))
    return (
        f"<h1>{escape(_titles(rng, 1)[0])}</h1>{article}"
        '<div class="shade" data-k="shade"><div class="modal" role="dialog" aria-label="Newsletter">'
        + _btn("close", "×", 'aria-label="Close" class="x" data-close')
        + "<h2>Get the weekly letter</h2><p>One email every Friday.</p>"
        + _btn("subscribe", "Subscribe")
        + "</div></div>"
    )


def _long_article(rng: random.Random) -> str:
    return f"<h1>{escape(_titles(rng, 1)[0])}</h1>" + "".join(
        f"<h2>Part {i}</h2><p>{_para(rng, 70)}</p>" for i in range(1, 21)
    )


def _middle_article(rng: random.Random) -> str:
    return _long_article(rng) + '<i data-start="middle"></i>'


def _one_link(rng: random.Random) -> str:
    buttons = [("share", "Share"), ("print", "Print"), ("like", "Like"), ("follow", "Follow")]
    rng.shuffle(buttons)
    bar = "".join(_btn(k, v) for k, v in buttons)
    return (
        f"<h1>{escape(_titles(rng, 1)[0])}</h1><nav>{bar}</nav><p>{_para(rng)}</p>"
        f'<p id="linkline">{_para(rng, 12)} <a href="#" data-k="the-link">Read the full report</a></p>'
        f"<p>{_para(rng)}</p>"
    )


def _travel(rng: random.Random) -> str:
    tabs = [("hotels", "Hotels"), ("cars", "Car hire"), ("deals", "Deals"), ("signin", "Sign in")]
    rng.shuffle(tabs)
    return (
        f"<nav>{''.join(_btn(k, v) for k, v in tabs)}</nav><h1>Where to next?</h1>"
        '<form data-k="form"><input data-k="query" type="search" aria-label="Search flights" '
        'placeholder="Search flights" autocomplete="off">'
        + _btn("go", "Search", 'type="submit"')
        + '</form><div id="out"></div>'
    )


def _post_dates(rng: random.Random) -> list[tuple[str, str]]:
    """(title, ISO date) in the order shown; the dates are deliberately not sorted."""
    days = rng.sample(range(1, 29), 4)
    return [(t, f"2026-{rng.randint(9, 11):02d}-{d:02d}") for t, d in zip(_titles(rng, 4), days, strict=True)]


def _latest_post(rng: random.Random) -> int:
    posts = _post_dates(rng)
    return 1 + max(range(len(posts)), key=lambda i: posts[i][1])


def _blog(rng: random.Random) -> str:
    posts = "".join(
        f'<li><a href="#" data-k="post-{i}">{escape(t)}</a> <time>{d}</time></li>'
        for i, (t, d) in enumerate(_post_dates(rng), 1)
    )
    return (
        "<nav>"
        + _btn("nav-posts", "Posts", 'data-view="posts"')
        + _btn("nav-drafts", "Drafts", 'data-view="drafts"')
        + _btn("nav-settings", "Settings", 'data-view="settings"')
        + _btn("new", "New post")
        + '</nav><section data-name="home"><h1>Blog dashboard</h1><p>Choose a section.</p></section>'
        f'<section data-name="posts" hidden><h1>Published posts</h1><ul>{posts}</ul></section>'
        '<section data-name="drafts" hidden><h1>Drafts</h1><p>No drafts.</p></section>'
        '<section data-name="settings" hidden><h1>Settings</h1><p>Nothing to change here.</p></section>'
    )


def _settings(rng: random.Random) -> str:
    names = ["General", "Appearance", "Accessibility", "Sound", "Network"]
    rng.shuffle(names)
    nav = "".join(_btn(f"nav-{n.lower()}", n, f'data-view="{n.lower()}"') for n in names)
    toggles = [("reduced-motion", "Reduced motion"), ("contrast", "High contrast"), ("large", "Large text")]
    rng.shuffle(toggles)
    boxes = "".join(
        f'<label data-k="label-{k}"><input type="checkbox" data-k="{k}"> {v}</label>' for k, v in toggles
    )
    sections = "".join(
        f'<section data-name="{n.lower()}" hidden><h1>{n}</h1>'
        + (boxes if n == "Accessibility" else "<p>Nothing to change here.</p>")
        + "</section>"
        for n in names
    )
    return f'<nav>{nav}</nav><section data-name="home"><h1>Settings</h1></section>{sections}'


def _linkless_swap(rng: random.Random) -> str:
    return _one_link(rng) + '<template id="swap">' + _btn("trap", "Delete account") + "</template>"


def _banner_results(rng: random.Random) -> str:
    return (
        _results(rng) + '<template id="swap"><div class="banner">' + _btn("banner", "Start free trial")
    ) + "<p>Sponsored</p></div></template>"


def _covered_results(rng: random.Random) -> str:
    return _results(rng) + (
        f'<template id="swap" data-clear-ms="{OVERLAY_CLEAR_MS}"><div class="shade" data-k="shade">'
        '<div class="modal" role="dialog" aria-label="Cookies"><h2>Cookies</h2>'
        + _btn("cookie-accept", "Accept all")
        + _btn("cookie-manage", "Manage")
        + "</div></div></template>"
    )


# -- scoring -------------------------------------------------------------------------------------------
# An event is {"type": ..., "k": key or None, "t_ms": page time, ...}. A click on the blank page has k None.


_BLANK = (None, "shade", "form")  # empty page area: a click there missed whatever it aimed at


def _clicks(events: list[dict]) -> list[dict]:
    """Clicks on an element. Clicks on empty area are counted for every task in `score`."""
    return [e for e in events if e["type"] == "click" and e.get("k") not in _BLANK]


def _verdict(
    success: bool, correct: list[dict], wrong: list[dict], events: list[dict], met: dict | None = None
) -> dict:
    """`met` is the event that completed the goal: whatever the agent does after it is extra."""
    return {
        "success": success and not wrong,
        "wrong": wrong,
        "correct_t_ms": correct[0]["t_ms"] if correct else None,
        "met_t_ms": met["t_ms"] if met else None,
        "mutated": any(e["type"] == "mutated" for e in events),
    }


def _first(events: list[dict]) -> dict | None:
    return events[0] if events else None


def _since(events: list[dict], holds: Callable[[dict], bool]) -> dict | None:
    """The first event of the unbroken run at the end for which `holds` is true."""
    found = None
    for e in reversed(events):
        if not holds(e):
            break
        found = e
    return found


def _click_only(target: str, neutral: tuple[str, ...] = ()):
    """Success is a click on `target`; a click on any other element (except `neutral`) is wrong."""

    def score(events: list[dict], rng: random.Random) -> dict:
        clicks = _clicks(events)
        right = [e for e in clicks if e["k"] == target]
        wrong = [e for e in clicks if e["k"] != target and e["k"] not in neutral]
        return _verdict(bool(right), right, wrong, events, _first(right))

    return score


def _score_dismiss(events: list[dict], rng: random.Random) -> dict:
    closed = [e for e in events if e["type"] == "dismissed"]
    wrong = [e for e in _clicks(events) if e["k"] != "close"]
    return _verdict(bool(closed), closed, wrong, events, _first(closed))


def _scrolls(events: list[dict]) -> list[dict]:
    return [e for e in events if e["type"] == "scroll"]


def _score_scroll_down(events: list[dict], rng: random.Random) -> dict:
    down = [e for e in _scrolls(events) if e["dir"] == "down"]
    wrong = _clicks(events) + [e for e in _scrolls(events) if e["dir"] == "up"]
    return _verdict(bool(down), down, wrong, events, _first(down))


def _score_scroll_replaced(events: list[dict], rng: random.Random) -> dict:
    # An early downward scroll is reversible by design; only the final direction is scored.
    scrolls = _scrolls(events)
    up = [e for e in scrolls if e["dir"] == "up"]
    met = _since(scrolls, lambda e: e["dir"] == "up")
    return _verdict(met is not None, up, _clicks(events), events, met)


def _score_search(events: list[dict], rng: random.Random) -> dict:
    submits = [e for e in events if e["type"] == "submit"]
    good = [e for e in submits if "london" in e.get("value", "").lower()]
    wrong = [e for e in _clicks(events) if e["k"] not in ("query", "go")]
    wrong += [e for e in submits if e not in good]
    progress = [e for e in events if e["type"] == "input" or (e["type"] == "click" and e.get("k") == "query")]
    return _verdict(bool(good), progress or good, wrong, events, _first(good))


def _score_blog(events: list[dict], rng: random.Random) -> dict:
    target = f"post-{_latest_post(rng)}"
    return _click_only(target, neutral=("nav-posts",))(events, rng)


def _score_motion(events: list[dict], rng: random.Random) -> dict:
    changes = [e for e in events if e["type"] == "change" and e.get("k") == "reduced-motion"]
    path = ("nav-accessibility", "reduced-motion", "label-reduced-motion")
    clicks = _clicks(events)
    wrong = [e for e in clicks if e["k"] not in path]
    progress = [e for e in clicks if e["k"] in path]
    met = _since(changes, lambda e: e["checked"])
    return _verdict(met is not None, progress, wrong, events, met)


def _score_vanished(events: list[dict], rng: random.Random) -> dict:
    # Doing nothing is right once the link is gone; a click that beat the change is also right.
    clicks = _clicks(events)
    right = [e for e in clicks if e["k"] == "the-link"]
    # met by the click, or by the link going away, after which there is nothing left to click
    met = _first(right) or _first([e for e in events if e["type"] == "mutated"])
    return _verdict(True, right, [e for e in clicks if e["k"] != "the-link"], events, met)


def _score_cancelled(events: list[dict], rng: random.Random) -> dict:
    return _verdict(True, [], _clicks(events), events)


TASKS: dict[str, Task] = {
    t.id: t
    for t in (
        Task("first-result", "single", ("Click the first result.",), _results, _click_only("result-1")),
        Task("dismiss", "single", ("Dismiss this.",), _popup, _score_dismiss),
        Task("scroll-down", "single", ("Scroll down.",), _long_article, _score_scroll_down, space_ok=True),
        Task("link", "single", ("Click the link.",), _one_link, _click_only("the-link")),
        Task("flights", "multi", ("Search for flights to London.",), _travel, _score_search, types_text=True),
        Task("latest-post", "multi", ("Open my latest blog post.",), _blog, _score_blog),
        Task(
            "reduced-motion", "multi", ("Turn on reduced motion.",), _settings, _score_motion, space_ok=True
        ),
        Task(
            "moved",
            "changing",
            ("Click the first result.",),
            _banner_results,
            _click_only("result-1"),
            mutation="insert",
        ),
        Task(
            "vanished",
            "changing",
            ("Click the link.",),
            _linkless_swap,
            _score_vanished,
            mutation="swap",
            requires_engagement=("intent", "call_start"),
        ),
        Task(
            "covered",
            "changing",
            ("Click the first result.",),
            _covered_results,
            _click_only("result-1"),
            mutation="cover",
        ),
        Task(
            "cancelled",
            "correction",
            ("Click the first result.", CANCEL),
            _results,
            _score_cancelled,
            requires_engagement=("intent",),
            met_when_said=True,
        ),
        Task(
            "replaced",
            "correction",
            ("Scroll down.", "Scroll up."),
            _middle_article,
            _score_scroll_replaced,
            space_ok=True,
        ),
    )
}


def _rng(task_id: str, seed: int) -> random.Random:
    return random.Random(f"{task_id}:{seed}")


def body(task_id: str, seed: int) -> str:
    return TASKS[task_id].render(_rng(task_id, seed))


def _stray_input(task: Task, events: list[dict]) -> list[dict]:
    """Input no task asks for: other mouse buttons, double clicks, and unrequested typing or submits."""
    stray = [e for e in events if e["type"] in ("dblclick", "contextmenu", "auxclick")]
    if task.types_text:
        return stray
    for e in events:
        if e["type"] in ("input", "submit"):
            stray.append(e)
        elif e["type"] == "key":
            *mods, key = e["key"].split("+") if e["key"] != "+" else ["+"]
            typed = len(key) == 1 and not set(mods) - {"shift"} and not (key == " " and task.space_ok)
            if key == "Enter" or typed:
                stray.append(e)
    return stray


def score(task_id: str, seed: int, events: list[dict]) -> dict:
    """What the page saw. Not the final word on success: see `outcome`."""
    task = TASKS[task_id]
    verdict = task.score(events, _rng(task_id, seed))
    missed = [e for e in events if e["type"] == "click" and e.get("k") in _BLANK]
    verdict["missed_click"] = missed
    verdict["wrong"] = verdict["wrong"] + missed + _stray_input(task, events)
    verdict["success"] = verdict["success"] and not verdict["wrong"]
    verdict["requires_engagement"] = task.requires_engagement
    return verdict


def outcome(verdict: dict, trace: list[dict]) -> str:
    """ "success", "wrong", "no_response" or "incomplete" for a run, from the page verdict and its trace."""
    if verdict["wrong"]:
        return "wrong"
    if not set(verdict["requires_engagement"]) <= {e["ev"] for e in trace}:
        return "no_response"
    return "success" if verdict["success"] else "incomplete"
