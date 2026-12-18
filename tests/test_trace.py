import threading

import pytest

from deskpilot.trace import Tracer, read_trace


def test_events_are_written_in_time_order_with_explicit_timestamps(tmp_path):
    path = tmp_path / "sub" / "t.jsonl"
    with Tracer(path, "r1") as tr:
        tr.emit("call_start", gen=1, trigger="a", cmd=None)
        tr.emit("speech_end_truth", t_ns=5)
    events = read_trace(path)
    assert [e["ev"] for e in events] == ["speech_end_truth", "call_start"]
    assert events[1] == {"t_ns": events[1]["t_ns"], "ev": "call_start", "run": "r1", "gen": 1, "trigger": "a"}


def test_rejects_unknown_events_reserved_keys_and_use_after_close(tmp_path):
    tr = Tracer(tmp_path / "t.jsonl", "r1")
    with pytest.raises(ValueError):
        tr.emit("made_up")
    with pytest.raises(ValueError):
        tr.emit("frame", run="other")
    tr.close()
    tr.close()
    with pytest.raises(RuntimeError):
        tr.emit("frame")


def test_no_event_is_lost_across_threads(tmp_path):
    path = tmp_path / "t.jsonl"
    with Tracer(path, "r1", flush_s=0.001) as tr:
        threads = [threading.Thread(target=lambda: [tr.emit("frame") for _ in range(500)]) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert len(read_trace(path)) == 2000
