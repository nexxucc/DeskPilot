import pytest

from bench.desktop.oracle import DesktopOracle


def ask(task: str, said: str, context: str = "") -> str | None:
    return DesktopOracle()((task, 0, f"instruction {said}"), context)


def test_folder_steps_follow_what_is_listed():
    first = 'a1 table cell "Projects. Folder" at 1,2\ne2 button "Back" at 3,4'
    second = 'a1 table cell "Reports. Folder" at 1,2'
    assert ask("files-open", "open the reports folder", first) == "dblclick a1"
    assert ask("files-open", "open the reports folder", second) == "dblclick a1\ndone"
    assert ask("files-open", "open the reports folder", "") == "wait"  # still loading
    with pytest.raises(LookupError):
        ask("files-open", "open the reports folder", 'e1 table cell "Other. Folder" at 1,2')


def test_calculator_keys_and_cross_tasks():
    keys = "\n".join(f'e{i} button "{k}" at 0,0' for i, k in enumerate("1 2 × 9 =".split()))
    assert (
        ask("calc-times", "calculate twelve times nine", keys)
        == "click e0\nclick e1\nclick e2\nclick e3\nclick e4\ndone"
    )
    with pytest.raises(LookupError):
        ask("calc-times", "calculate twelve times nine", 'e0 button "1" 0,0,1,1')
    assert ask("open-calculator", "open the calculator") == 'open "calculator"\ndone'
    assert ask("switch-back", "go back to the browser") == 'open "browser"\ndone'


def test_kitty_is_typed_into_the_terminal_element():
    assert (
        ask("kitty-type", "type hello world", 't0x55e9 terminal "Terminal" 0,0,5,5 editable')
        == 'type t0x55e9 "hello world"\ndone'
    )


def test_unknown_task_or_sentence_is_not_answered():
    assert ask("nope", "x") is None
    assert ask("kitty-type", "something else") is None


def test_calculator_goes_on_after_the_clicks_already_made():
    keys = "\n".join(f'a{i} button "{k}" 0,0,1,1' for i, k in enumerate("1 2 × 9 =".split()))
    context = keys + "\nAlready done:\nclick a0 (1)\nclick a1 (2)"
    assert ask("calc-times", "calculate twelve times nine", context) == "click a2\nclick a3\nclick a4\ndone"


def test_refused_click_is_not_counted_as_made():
    from bench.desktop.oracle import _done

    context = (
        'Already done:\nclick a7  (button "7")  (not done: target covered)\n'
        'click a9  (button "5")\nInstruction: x'
    )
    assert _done(context) == 1


def _calc_context():
    return (
        'Window: "Calculator" (calculator)\nElements:\n'
        + "\n".join(f'a{i} button "{n}" 0,0,1,1' for i, n in enumerate(["7", "+", "5", "="], 1))
        + "\nInstruction: Calculate seven plus five."
    )


def test_picture_decides_clicks_wait_and_done():
    from bench.desktop.oracle import DesktopOracle

    key = ("calc-covered", 1, "instruction calculate seven plus five")
    shown = [("", False)]
    oracle = DesktopOracle(screen=lambda: shown[0])
    assert oracle(key, _calc_context()) == "click a1\nclick a2\nclick a3\nclick a4"
    shown[0] = ("7+", False)
    assert oracle(key, _calc_context()) == "click a3\nclick a4"
    shown[0] = ("", True)  # a window lies over the calculator
    assert oracle(key, _calc_context()) == "wait"
    shown[0] = ("12", False)
    assert oracle(key, _calc_context()) == "done"
