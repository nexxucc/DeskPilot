import pytest

from deskpilot.execute.risk import classify, typing_level
from deskpilot.state import Element, Rect


def el(name, role="button", editable=False):
    return Element("e1", "fp", "atspi", role, name, Rect(0, 0, 10, 10), True, editable, "w")


@pytest.mark.parametrize("name", ["Delete", "Move to Trash", "Empty Trash", "Delete Permanently", "Replace"])
def test_files_destructive_controls_need_confirmation(name):
    assert classify("click", (), el(name), None, [], "files") == "irreversible"


def test_files_harmless_controls_and_same_names_elsewhere():
    assert classify("click", (), el("New Folder"), None, [], "files") == "normal"
    assert classify("click", (), el("Replace"), None, [], "calculator") == "normal"


def test_files_shift_delete_and_delete_key():
    assert classify("key", ("shift+Delete",), None, el("list", "list"), [], "files") == "irreversible"
    assert classify("key", ("Delete",), None, None, [], "files") == "irreversible"


@pytest.mark.parametrize("name", ["Save", "Keep current format", "Don't Save", "Close without saving"])
def test_libreoffice_save_over_and_discard(name):
    assert classify("click", (), el(name), None, [], "libreoffice") == "irreversible"


def test_libreoffice_save_keys_ask_but_typing_does_not():
    assert classify("key", ("ctrl+s",), None, el("text", "text", True), [], "libreoffice") == "irreversible"
    assert classify("key", ("ctrl+z",), None, el("text", "text", True), [], "libreoffice") == "normal"
    assert classify("type", ("save the date",), el("Body", "text", True), None, [], "libreoffice") == "normal"


def test_terminal_enter_always_asks_whatever_the_focus():
    assert classify("key", ("Enter",), None, el("t", "text", True), [], "kitty") == "irreversible"
    assert classify("key", ("Enter",), None, None, [], "kitty") == "irreversible"
    assert classify("key", ("ctrl+l",), None, None, [], "kitty") == "normal"


def test_terminal_text_with_newline_asks_and_plain_text_does_not():
    assert typing_level("ls\n", el("t", "terminal", True), [], "kitty") == "irreversible"
    assert classify("type", ("ls\n",), None, None, [], "kitty") == "irreversible"
    assert typing_level("ls -la", el("t", "terminal", True), [], "kitty") == "normal"


def test_calc_return_in_a_cell_or_input_line_is_normal():
    cell = el("B3", "table cell")
    line = el("Input line", "text", True)
    for focus in (cell, line):
        assert classify("key", ("Return",), None, focus, [], "libreoffice-calc") == "normal"


def test_return_elsewhere_keeps_todays_rule():
    cell = el("B3", "table cell")
    assert classify("key", ("Return",), None, None, [], "files") == "irreversible"
    assert classify("key", ("Return",), None, cell, [], "kitty") == "irreversible"
    assert classify("key", ("Return",), None, None, [], "libreoffice") == "irreversible"
    assert classify("key", ("Return",), None, None, [], "libreoffice-calc") == "normal"  # focus unknown
    assert classify("key", ("Return",), None, el("Delete"), [], "libreoffice-calc") == "irreversible"
    assert classify("key", ("Return",), None, cell, [], "libreoffice") == "normal"
    assert classify("key", ("ctrl+s",), None, cell, [], "libreoffice-calc") == "irreversible"
    assert classify("key", ("Return",), None, el("Delete", "button"), [], "libreoffice") == "irreversible"
