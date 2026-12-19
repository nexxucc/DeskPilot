import json
from types import SimpleNamespace

from bench import live_check


def test_a_crash_is_written_down_and_names_our_line(tmp_path):
    try:
        raise ExceptionGroup("tasks", [KeyError("id")])
    except ExceptionGroup as error:
        text = live_check.report_crash(error, tmp_path / "out")
    assert text.startswith("Aborted: KeyError: 'id'")
    assert "KeyError" in (tmp_path / "out" / "error.txt").read_text()


def test_a_closed_share_prompt_says_to_run_again(tmp_path):
    try:
        raise RuntimeError("Start: refused or cancelled (code 2)")
    except RuntimeError as error:
        text = live_check.report_crash(error, tmp_path)
    assert "run the same command again" in text and "test_live_check.py:" in text


def test_the_wait_grows_with_the_picture_calls_of_the_last_task():
    assert live_check.wait_before_next([], 0, 25, now=100) == 0
    assert live_check.wait_before_next([100.0], 0, 25, now=105) == 20
    assert live_check.wait_before_next([80.0, 100.0], 0, 25, now=101) == 49
    assert live_check.wait_before_next([100.0], 1, 25, now=200) == 0


def test_the_chosen_element_is_named_even_for_a_refused_answer():
    context = 'Window: "w" (b)\nElements:\ne6 link "Harbour" 1,2,3,4'
    assert live_check.chosen("click <e6>\ndone", context) == ['click <e6> -> e6 link "Harbour" 1,2,3,4']
    assert live_check.chosen('type e9 "e6"', context) == ['type e9 "e6" -> e9 is not in the list']


def test_a_recorded_answer_keeps_the_element_list(tmp_path, monkeypatch):
    def record(client, req, *args):
        (client.record_dir / "a.json").write_text('{"chunks": []}')

    monkeypatch.setattr(live_check.ModelClient, "_record", record)
    client = live_check.Capped([], base_url="http://127.0.0.1:9", record_dir=tmp_path)
    client._record(SimpleNamespace(context='e6 link "Harbour"'))
    saved = json.loads((tmp_path / "a.json").read_text())
    assert saved == {"chunks": [], "context": 'e6 link "Harbour"'}


class Keys:
    """A monitor that sees these gaps between Escape presses, firing as the real one does."""

    def __init__(self, gaps):
        self.gaps, self.closed = gaps, False

    def start(self):
        for gap in self.gaps:
            self.on_escape(gap)
            if gap is not None and gap <= 1.0:
                self.on_kill()

    def close(self):
        self.closed = True


async def test_the_kill_test_tells_a_slow_press_from_none(capsys):
    slow = Keys([None, 1.4])
    assert not await live_check.kill_test(0.05, slow)
    out = capsys.readouterr().out
    assert "1.40 s after" in out and "NOT passed" in out and slow.closed
    assert await live_check.kill_test(0.05, Keys([None, 0.6]))
    assert "PASSED" in capsys.readouterr().out
