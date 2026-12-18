import json
import time
from urllib.parse import quote

import httpx
import pytest

from bench import replay

MS = 1_000_000
DELAYS = {
    "ttft_ns": {"image": [60 * MS, 80 * MS], "text": [30 * MS]},
    "gap_ns": [5 * MS],
    "tail_ns": [5 * MS],
}


def _chunk(text):
    return json.dumps({"choices": [{"delta": {"content": text}}]})


def _write(
    root, name, tokens, synthetic=False, live=True, status="ok", image_bytes=10, purpose="p0-2-image", **stats
):
    events = [json.dumps({"choices": [{"delta": {"role": "assistant"}}]})]
    events += [_chunk(t) for t in tokens] + [json.dumps({"choices": [], "usage": {"total_tokens": 9}})]
    events.append("[DONE]")
    record = {
        "live": live,
        "synthetic": synthetic,
        "request": {
            "purpose": purpose,
            "scene": "link",
            "step": 0,
            "instruction_normalised": "click the link",
            "image_bytes": image_bytes,
            "max_tokens": 200,
        },
        "stats": {"status": status, "first_token_ns": 100 * MS, "done_ns": 130 * MS, **stats},
        "chunks": [[(100 + 10 * i) * MS, d] for i, d in enumerate(events)],
    }
    (root / name).write_text(json.dumps(record))


HTTP = httpx.Client()  # made once: creating a client costs far more than the delays under test


def _call(server, key="link/0/click the link", image=True, max_tokens=200, stop_after=None):
    content = [{"type": "image_url", "image_url": {"url": "data:,"}}] if image else []
    body = {
        "max_completion_tokens": max_tokens,
        "messages": [{"role": "user", "content": content + [{"type": "text", "text": "x"}]}],
    }
    text, times, start = "", [], time.monotonic_ns()
    with HTTP.stream(
        "POST", server.base_url + "/chat/completions", json=body, headers={"x-replay-key": quote(key)}
    ) as response:
        if response.status_code != 200:
            return response.status_code, "", []
        for line in response.iter_lines():
            if line.startswith("data: ") and (delta := replay._content(line[6:])):
                text += delta
                times.append(time.monotonic_ns() - start)
                if stop_after == len(times):
                    break
    return 200, text, times


@pytest.fixture
def server(tmp_path):
    _write(tmp_path, "a.json", ["click ", "e4", "\n"])
    s = replay.ReplayServer(replay.load_recordings(tmp_path), DELAYS, seed=3).start()
    yield s
    s.stop()


def test_replays_the_recorded_answer_at_the_drawn_time(server):
    status, text, times = _call(server)
    drawn = server.log[0]["first_token_ns"]
    assert (status, text) == (200, "click e4\n")
    assert drawn in DELAYS["ttft_ns"]["image"]
    assert drawn <= times[0] < drawn + 60 * MS
    assert times[-1] >= drawn + 2 * 5 * MS  # from the request, so a late first read cannot shrink it
    assert _call(server, image=False)[2][0] >= 30 * MS
    assert server.log[1]["mode"] == "text" and server.log[1]["recorded_mode"] == "image"


def test_same_seed_gives_the_same_delays_in_any_order():
    keys = [("a", 0, "x"), ("b", 1, "y")]
    forward = [replay.draw(DELAYS, 5, k, 0, "image", 3) for k in keys]
    backward = [replay.draw(DELAYS, 5, k, 0, "image", 3) for k in reversed(keys)]
    assert forward == backward[::-1]


def test_missing_key_is_an_error(server):
    assert _call(server, key="link/1/click the link")[0] == 404
    assert _call(server, key="nonsense")[0] == 400
    assert [e["status"] for e in server.log] == [404, 400]


def test_warm_up_gets_no_text(server):
    assert _call(server, max_tokens=1)[:2] == (200, "")


def test_cancelling_stops_the_stream(tmp_path):
    _write(tmp_path, "a.json", [str(i) for i in range(20)])
    delays = DELAYS | {"gap_ns": [40 * MS]}
    s = replay.ReplayServer(replay.load_recordings(tmp_path), delays).start()
    try:
        _call(s, stop_after=1)
        deadline = time.monotonic() + 2
        while not s.log[0]["cancelled"]:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert s.log[0]["tokens_sent"] < 5
    finally:
        s.stop()


def test_only_good_live_recordings_and_opted_in_synthetic_ones_are_served(tmp_path):
    _write(tmp_path, "failed.json", ["a"], status="error")
    _write(tmp_path, "from-replay.json", ["b"], live=False)
    _write(tmp_path, "hand.json", ["c"], synthetic=True, live=False)
    recordings = replay.load_recordings(tmp_path)
    assert [r.synthetic for r in recordings[("link", 0, "click the link")]] == [True]
    plain = replay.ReplayServer(recordings, DELAYS)
    opted = replay.ReplayServer(recordings, DELAYS, allow_synthetic=True)
    assert plain.recordings == {} and len(opted.recordings) == 1
    plain.server_close()
    opted.server_close()


def test_delay_sample_pools_only_the_plain_probe_calls(tmp_path):
    _write(tmp_path, "a.json", ["x", "y"])
    _write(tmp_path, "t.json", ["x"], image_bytes=0, purpose="p0-2-text")
    for purpose in ("p0-2-warmed", "p0-2-warmup", "p0-2-split", "live"):
        _write(tmp_path, f"{purpose}.json", ["x", "y"], purpose=purpose, first_token_ns=999 * MS)
    _write(tmp_path, "hand.json", ["x"], synthetic=True)
    delays = replay.build_delays(replay.load_recordings(tmp_path))
    assert replay.DELAY_PURPOSES == {"p0-2-image", "p0-2-text"}
    assert delays["source"]["n"] == {"image": 1, "text": 1}
    assert delays["ttft_ns"] == {"image": [100 * MS], "text": [100 * MS]}
    assert delays["gap_ns"] == [10 * MS]
    assert delays["source"]["dates"]
