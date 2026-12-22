from deskpilot.listen.apps import fix_app_name
from deskpilot.listen.text import canonical

APPS = ["Konsole", "Kdenlive", "Windscribe", "Gwenview", "Files"]


def test_misheard_name_after_a_trigger_is_replaced():
    assert fix_app_name("Open Console.", APPS) == "open konsole"
    assert fix_app_name("Launch wind scribe", APPS) == "launch windscribe"


def test_other_sentences_are_left_alone():
    assert fix_app_name("Search for console profiles.", APPS) == "search for console profiles"
    assert fix_app_name("Open the terminal.", APPS) == "open the terminal"


def test_allowed_apps_are_always_known():
    assert fix_app_name("Open the calculater", []) == "open the calculator"
    assert fix_app_name("Switch to the kitty", []) == "switch to the kitty"
    assert fix_app_name("Open files", APPS) == "open files"
    assert fix_app_name("Open the tur minal", []) == "open the terminal"


def test_task_sentences_are_not_changed():
    for text in (
        "Open the Reports folder",
        "Open the Photos folder",
        "Go back to the browser",
        "Calculate twelve times nine",
        "Put forty two in the first cell",
    ):
        assert fix_app_name(text, []) == canonical(text)
