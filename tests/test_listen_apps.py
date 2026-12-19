from deskpilot.listen.apps import fix_app_name

APPS = ["Konsole", "Kdenlive", "Windscribe", "Gwenview", "Files"]


def test_misheard_name_after_a_trigger_is_replaced():
    assert fix_app_name("Open Console.", APPS) == "open konsole"
    assert fix_app_name("Launch wind scribe", APPS) == "launch windscribe"


def test_other_sentences_are_left_alone():
    assert fix_app_name("Search for console profiles.", APPS) == "search for console profiles"
    assert fix_app_name("Open the terminal.", APPS) == "open the terminal"
