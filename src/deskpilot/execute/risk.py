"""How much harm a command can do, decided locally from the verb and the element it acts on.

reversible: only moves the view or the pointer. normal: needs a complete utterance.
irreversible: needs the user's confirmation. When in doubt, the higher level.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from deskpilot.state import Element

Level = Literal["reversible", "normal", "irreversible"]

# verbs wherever they appear in a name
_ALWAYS = (
    r"send|delete|remove|buy|pay|purchase|publish|discard|overwrite|erase|uninstall|deactivate|revoke"
    r"|unsubscribe|transfer|check ?out|place (an |your |the )?order|confirm (purchase|payment)"
    r"|sign ?out|log ?out|empty (the )?(trash|bin)|quit without saving"
)
# also nouns ("Sort order", "New post"): only as the leading verb
_LEADING = r"post|order|format|reset|submit"
_ANYWHERE = re.compile(rf"\b({_ALWAYS})\b", re.IGNORECASE)
_AT_START = re.compile(rf"^\W*({_ALWAYS}|{_LEADING})\b", re.IGNORECASE)
_LEADS = re.compile(rf"^\W*({_LEADING})\b", re.IGNORECASE)
_SUBMITS_FORM = re.compile(
    r"\b(send|pay|buy|order|purchase|submit|post|publish|transfer|check ?out|confirm)\b", re.IGNORECASE
)
_SEARCH = re.compile(r"search|address", re.IGNORECASE)
# Outside the browser (desktop.md section 6). Matched on the control's name, for that app only.
_APP_NAMES = {
    "files": re.compile(
        r"\b(delete|move to (the )?(trash|bin)|trash|empty (the )?(trash|bin)|replace|rename)\b", re.I
    ),
    "libreoffice": re.compile(
        r"\b(save|keep current format|don.?t save|discard|close without saving|overwrite|replace)\b", re.I
    ),
}
_APP_KEYS = {"libreoffice": frozenset({"ctrl+s", "ctrl+shift+s"}), "files": frozenset({"shift+delete"})}
_ENTER = frozenset({"enter", "return", "kp_enter"})
_DELETE = frozenset({"delete", "kp_delete"})


def classify(
    verb: str,
    args: tuple,
    element: Element | None,
    focused: Element | None,
    on_screen: Sequence[Element],
    app: str = "browser",
) -> Level:
    """`app` is the active allowed app ("files", "libreoffice", "kitty", ...).
    `element` is what the command points at. `focused` is what has the keyboard now, None if unknown;
    it matters for `key`, and for the text of `type` once the field has been clicked.
    """
    calc = app == "libreoffice-calc"
    app = "libreoffice" if calc else app
    if verb in ("scroll", "hover"):
        return "reversible"
    if verb == "key":
        if calc and _is_enter(args[0]) and (focused is None or _in_sheet(focused)):
            return "normal"  # commits a cell entry; sends nothing (the sheet often reports no focus)
        if _app_key(app, args[0]):
            return "irreversible"
        return _key_level(args[0], focused, on_screen, app)
    if verb in ("click", "dblclick", "rclick", "click_xy") and _app_control(app, element):
        return "irreversible"
    if verb == "type" and app == "kitty" and ("\n" in args[0] or "\r" in args[0]):
        return "irreversible"  # a terminal runs what is typed; the text itself never carries the Enter
    if verb in ("click", "dblclick", "rclick", "click_xy", "type") and _is_dangerous_control(element):
        return "irreversible"
    if verb == "type" and ("\n" in args[0] or "\r" in args[0]):
        return "irreversible" if _enter_submits(element, on_screen) else "normal"
    return "normal"


def _app_control(app: str, element: Element | None) -> bool:
    pattern = _APP_NAMES.get(app)
    return bool(pattern and element is not None and not element.editable and pattern.search(element.name))


def _app_key(app: str, combo: str) -> bool:
    return combo.lower().replace(" ", "") in _APP_KEYS.get(app, ())


def typing_level(
    text: str, focused: Element | None, on_screen: Sequence[Element], app: str = "browser"
) -> Level:
    """The same text, judged by where the keys will really land."""
    newline = "\n" in text or "\r" in text
    app = "libreoffice" if app == "libreoffice-calc" else app
    if app == "kitty" and newline:
        return "irreversible"
    if focused is None:
        return "irreversible" if newline or " " in text else "normal"
    if newline and _enter_submits(focused, on_screen):
        return "irreversible"
    if " " in text and _is_dangerous_control(focused):
        return "irreversible"
    return "normal"


def _is_dangerous_name(name: str, role: str) -> bool:
    if role == "link":  # a title such as "How to delete cookies" only goes somewhere
        return bool(_AT_START.search(name))
    return bool(_ANYWHERE.search(name) or _LEADS.search(name))


def _is_dangerous_control(element: Element | None) -> bool:
    """A text field called "Send to" is safe to click; a button called "Send" is not."""
    return element is not None and not element.editable and _is_dangerous_name(element.name, element.role)


def _enter_submits(focused: Element | None, on_screen: Sequence[Element]) -> bool:
    if focused is None or focused.role == "terminal":
        return True
    if focused.role == "searchbox" or (focused.editable and _SEARCH.search(focused.name)):
        return False
    if not focused.editable:
        return _is_dangerous_control(focused)  # Enter activates it
    return any(
        el.enabled and el.role != "link" and _is_dangerous_control(el) and _SUBMITS_FORM.search(el.name)
        for el in on_screen
    )


_CELL = re.compile(r"^\$?[A-Z]{1,3}\$?\d{1,7}$")
_INPUT_LINE = re.compile(r"input ?line", re.IGNORECASE)


def _is_enter(combo: str) -> bool:
    *_, key = combo.lower().split("+")
    return key in _ENTER


def _in_sheet(focused: Element | None) -> bool:
    """Focus is a spreadsheet cell (named A1, B12, ...) or the formula input line."""
    if focused is None:
        return False
    if focused.role == "table cell":
        return bool(_CELL.match(focused.name.strip()))
    return focused.editable and bool(_INPUT_LINE.search(focused.name))


def _key_level(
    combo: str, focused: Element | None, on_screen: Sequence[Element], app: str = "browser"
) -> Level:
    *modifiers, key = combo.lower().split("+")
    if key in _ENTER:
        dangerous = app == "kitty" or _enter_submits(focused, on_screen)
    elif key in _DELETE:  # outside a text field it deletes the selected item
        dangerous = "shift" in modifiers or focused is None or not focused.editable
    elif key == "space":
        dangerous = focused is None or _is_dangerous_control(focused)
    else:
        dangerous = key == "q" and "ctrl" in modifiers
    return "irreversible" if dangerous else "normal"
