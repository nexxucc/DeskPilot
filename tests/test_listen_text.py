from deskpilot.listen.text import canonical, word_errors


def test_spellings_and_numbers_compare_equal():
    assert canonical("Okay, maximise this window.") == canonical("OK MAXIMIZE THIS WINDOW")
    assert canonical("Skip forward 10 seconds.") == "skip forward 10 seconds"
    assert canonical("skip forward ten seconds") == "skip forward 10 seconds"
    assert canonical("turn it down to ninety percent") == canonical("Turn it down to 90%.")
    assert canonical("two hundred fifty grams") == "250 grams"
    assert canonical("tab one two") == "tab 1 2"


def test_word_errors():
    assert word_errors("Close the tab.", "close the tab") == (0, 3)
    assert word_errors("Close the tab.", "close a tab now") == (2, 3)
    assert word_errors("Undo.", "") == (1, 1)
