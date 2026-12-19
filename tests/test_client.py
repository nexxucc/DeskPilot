import json

import httpx
import pytest

from deskpilot.infer.client import ModelClient, ModelError
from deskpilot.infer.ledger import BudgetExceeded, Ledger
from deskpilot.state import Request

REQ = Request(system="rules", instruction="Click OK.", context="e1 button OK", image=b"jpg", scene="s")


def sse(*texts, usage=None):
    events = [{"choices": [{"delta": {"content": t}}]} for t in texts]
    events.append({"choices": [], "usage": usage or {"total_tokens": 50}})
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


def make_client(tmp_path, handler, url="https://api.example.com/v1", **kw):
    return ModelClient(url, Ledger(tmp_path / "ledger.jsonl"), transport=httpx.MockTransport(handler), **kw)


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")


async def test_stream_records_stats_ledger_and_fixture(tmp_path):
    seen = []

    def handler(request):
        seen.append((request.headers, json.loads(request.content)))
        return httpx.Response(200, text=sse("click e1\n", "done"))

    client = make_client(tmp_path, handler, record_dir=tmp_path / "rec")
    assert [t async for t in client.stream(REQ)] == ["click e1\n", "done"]
    headers, body = seen[0]
    assert body["reasoning_effort"] == "none"
    assert [c["type"] for c in body["messages"][1]["content"]] == ["image_url", "text", "text"]
    assert body["messages"][1]["content"][-1]["text"] == "Click OK."
    assert "authorization" not in headers  # the key goes to Groq only
    assert client.last_stats.status == "ok"
    assert client.last_stats.first_newline_ns >= client.last_stats.first_token_ns
    end = json.loads((tmp_path / "ledger.jsonl").read_text().splitlines()[-1])
    assert end["total_tokens"] == 50 and end["status"] == "ok"
    (fixture,) = (tmp_path / "rec").iterdir()
    assert json.loads(fixture.read_text())["request"]["instruction_normalised"] == "click ok"


async def test_late_instruction_completes_the_body(tmp_path):
    bodies = []

    async def handler(request):
        bodies.append(json.loads(await request.aread()))
        return httpx.Response(200, text=sse("done"))

    async def later():
        return 'say "hi"'

    client = make_client(tmp_path, handler)
    assert [t async for t in client.stream(REQ, late_instruction=later)] == ["done"]
    assert bodies[0]["messages"][1]["content"][-1]["text"] == 'say "hi"'


async def test_local_replay_skips_ledger_and_sends_key(tmp_path):
    seen = []

    def handler(request):
        seen.append(request.headers)
        return httpx.Response(200, text=sse("done"))

    client = make_client(tmp_path, handler, url="http://127.0.0.1:8000/v1")
    [t async for t in client.stream(REQ)]
    assert seen[0]["x-replay-key"] == "s/0/click%20ok"
    assert "authorization" not in seen[0]
    assert not (tmp_path / "ledger.jsonl").exists()


async def test_http_error_is_counted(tmp_path):
    client = make_client(tmp_path, lambda r: httpx.Response(429, headers={"retry-after": "7"}))
    with pytest.raises(ModelError) as err:
        await client.warm(REQ)
    assert err.value.retry_after_s == 7
    assert client.ledger.used_today() == 1


async def test_refused_call_is_never_sent(tmp_path):
    sent = []
    client = make_client(tmp_path, lambda r: sent.append(r))
    client.ledger.max_calls_day = 0
    with pytest.raises(BudgetExceeded):
        await client.warm(REQ)
    assert sent == []


def test_ledger_limits(tmp_path):
    now = [1000.0]
    ledger = Ledger(tmp_path / "l.jsonl", max_calls_day=3, max_calls_minute=2, clock=lambda: now[0])
    ledger.reserve("t", 10)
    now[0] += 30
    ledger.reserve("t", 10)
    with pytest.raises(BudgetExceeded, match="per minute") as err:
        ledger.reserve("t", 10)
    assert err.value.retry_after_s == pytest.approx(30.1)
    now[0] += 31
    ledger.reserve("t", 10)
    now[0] += 100
    with pytest.raises(BudgetExceeded, match="calls per 24 h"):
        ledger.reserve("t", 10)
    now[0] += 86_400
    ledger.reserve("t", 10)


def test_ledger_token_limit_uses_reported_usage(tmp_path):
    ledger = Ledger(tmp_path / "l.jsonl")
    first = ledger.reserve("t", 100)
    ledger.finish(first, total_tokens=7_950)
    with pytest.raises(BudgetExceeded, match="tokens per minute"):
        ledger.reserve("t", 100)


@pytest.mark.parametrize(("reason", "last"), [("stop", ["\n"]), ("length", [])])
async def test_only_a_finished_answer_gets_its_last_newline(tmp_path, reason, last):
    events = [{"choices": [{"delta": {"content": "click e1"}}]}, {"choices": [{"finish_reason": reason}]}]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    client = make_client(tmp_path, lambda r: httpx.Response(200, text=body))
    assert [t async for t in client.stream(REQ)] == ["click e1", *last]


def test_the_minute_limit_counts_what_the_server_charges_and_refills(tmp_path):
    now = [1000.0]
    ledger = Ledger(tmp_path / "l.jsonl", clock=lambda: now[0])
    for _ in range(3):  # three pictures five seconds apart pass, as they do at the server
        call = ledger.reserve("t", 2_760)
        ledger.finish(call, total_tokens=1_420)
        now[0] += 5
    with pytest.raises(BudgetExceeded, match="tokens per minute") as err:
        Ledger(ledger.path, clock=lambda: now[0]).reserve("t", 2_760)  # shared through the file
    now[0] += err.value.retry_after_s
    ledger.reserve("t", 2_760)
