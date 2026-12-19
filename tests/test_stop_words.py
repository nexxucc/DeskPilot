import pytest

from deskpilot.listen.stop import is_stop


@pytest.mark.parametrize(
    "text",
    [
        "Stop.",
        "Stop, stop.",
        "Wait!",
        "cancel",
        "Never mind.",
        "nevermind",
        "Hold on.",
        "hold it",
        "Scratch that.",
        "Cancel that request now.",
        "Please stop.",
        "Stop this task immediately.",
        "Cancel the last command, please.",
        "Stop typing.",
        "Hey Jeeves, stop.",
        "Hey Jeeves, no, cancel that.",
        "No, cancel that.",
        "Wait, stop this task.",
        "Hold it there.",
        "Hold off.",
        "Hold off on sending.",
        "Stop what you're doing.",
        "Stop controlling the browser.",
    ],
)
def test_stop_phrases(text):
    assert is_stop(text)


@pytest.mark.parametrize(
    "text",
    [
        "stop the music",
        "cancel my meeting",
        "Cancel my 3 pm meeting.",
        "Cancel the meeting.",
        "Stop the Vite dev server.",
        "Wait for the page to load.",
        "Don't stop.",
        "okay",
        "no",
        "No, don't.",
        "Hey Jeeves, stop the music.",
        "Hold off on the release.",
        "Stop controlling the music.",
        "",
    ],
)
def test_tasks_are_not_stops(text):
    assert not is_stop(text)
