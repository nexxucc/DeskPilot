"""Streaming chat client for Groq, or for a local replay server speaking the same protocol.

One `ModelClient` keeps one warm HTTP/2 connection. Every call to a non-local host is checked against and
recorded in the call ledger first. A caller that stops reading early must `aclose()` the stream.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx

from deskpilot.infer.ledger import Ledger
from deskpilot.state import Request, normalise, now_ns

GROQ_URL = "https://api.groq.com/openai/v1"
MODEL = "qwen/qwen3.8-27b"
ROOT = Path(__file__).resolve().parents[3]
# What the per-minute limiter takes, which is more than the reported usage (measured 2026-12-18).
IMAGE_CHARGE = 2_760  # a call with one 1280x720 frame
TEXT_CHARGE = 650
IMAGE_TOKENS = 2_048  # the limiter's flat count for the frame itself
_LATE = "@@LATE_INSTRUCTION@@"


class ModelError(RuntimeError):
    def __init__(self, status: int, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(f"model call failed with HTTP {status}: {message}")
        self.status = status
        self.retry_after_s = retry_after_s


@dataclass
class CallStats:
    """Times are nanoseconds after the request was started; None means it never happened."""

    purpose: str
    t_start_ns: int
    status: str = "cancelled"  # "ok" | "cancelled" | "error"
    first_token_ns: int | None = None
    first_newline_ns: int | None = None
    done_ns: int | None = None
    body_sent_ns: int | None = None  # set only when the instruction was sent late
    http_version: str = ""
    text: str = ""
    finish_reason: str | None = None
    reasoning: str = ""  # must stay empty: thinking is off
    usage: dict = field(default_factory=dict)
    ratelimit: dict = field(default_factory=dict)


def data_dir() -> Path:
    return Path(os.environ.get("DESKPILOT_DATA") or ROOT / "data")


def _api_key() -> str:
    key = os.environ.get("GROQ_API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "GROQ_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set")
    return key


def build_body(req: Request, instruction: str, max_tokens: int) -> dict:
    content: list[dict] = []
    if req.image is not None:
        url = "data:image/jpeg;base64," + base64.b64encode(req.image).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    if req.context:
        content.append({"type": "text", "text": req.context})
    content.append({"type": "text", "text": instruction})
    return {
        "model": MODEL,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "none",
        "temperature": 0,
        "max_completion_tokens": max_tokens,
        "messages": [{"role": "system", "content": req.system}, {"role": "user", "content": content}],
    }


class ModelClient:
    def __init__(
        self,
        base_url: str | None = None,
        ledger: Ledger | None = None,
        record_dir: Path | None = None,
        on_stats: Callable[[CallStats], None] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("DESKPILOT_BASE_URL") or GROQ_URL).rstrip("/")
        self.live = urlsplit(self.base_url).hostname not in ("127.0.0.1", "localhost", "::1")
        # The key is read only for Groq, so it is never sent anywhere else.
        headers = {"content-type": "application/json"}
        if urlsplit(self.base_url).hostname == urlsplit(GROQ_URL).hostname:
            headers["authorization"] = f"Bearer {_api_key()}"
        self.ledger = (ledger or Ledger(data_dir() / "api-ledger.jsonl")) if self.live else None
        self.record_dir = record_dir
        self.on_stats = on_stats
        self.last_stats: CallStats | None = None
        self._http = httpx.AsyncClient(
            http2=True,
            headers=headers,
            timeout=httpx.Timeout(20.0, connect=5.0),
            limits=httpx.Limits(max_connections=2, keepalive_expiry=120.0),
            transport=transport,
        )

    async def connect(self) -> None:
        """Open the connection ahead of the first call. Not a model call."""
        await self._http.get(self.base_url + "/models")

    async def aclose(self) -> None:
        await self._http.aclose()

    async def warm(self, req: Request) -> None:
        """Send the request with `max_tokens=1`. It costs one call from the budget."""
        async for _ in self.stream(req, max_tokens=1):
            pass

    async def stream(
        self,
        req: Request,
        *,
        max_tokens: int | None = None,
        late_instruction: Callable[[], Awaitable[str]] | None = None,
    ) -> AsyncIterator[str]:
        """Yield the answer's text as it arrives.

        With `late_instruction`, the body up to the instruction is sent at once and the rest when the
        awaitable returns; `req.instruction` is then ignored.
        """
        max_tokens = max_tokens or req.max_tokens
        instruction = _LATE if late_instruction else req.instruction
        body = json.dumps(build_body(req, instruction, max_tokens)).encode()
        call_id = None
        if self.ledger:
            chars = len(req.system) + len(req.context) + len(req.instruction)
            text = chars // 3 + max_tokens
            estimate = max(IMAGE_CHARGE, text + IMAGE_TOKENS) if req.image else max(TEXT_CHARGE, text)
            call_id = self.ledger.reserve(req.purpose, estimate)
        stats = CallStats(req.purpose, t_start_ns=now_ns())
        chunks: list[tuple[int, str]] = []
        sent: list[str] = [req.instruction]

        def elapsed() -> int:
            return now_ns() - stats.t_start_ns

        async def split_body() -> AsyncIterator[bytes]:
            head, tail = body.split(_LATE.encode())
            yield head
            sent[0] = await late_instruction()
            yield json.dumps(sent[0])[1:-1].encode() + tail
            stats.body_sent_ns = elapsed()

        headers = {}
        if not self.live:
            key = f"{req.scene}/{req.step}/{normalise(req.instruction)}"
            headers["x-replay-key"] = quote(key)
        try:
            async with self._http.stream(
                "POST",
                self.base_url + "/chat/completions",
                content=split_body() if late_instruction else body,
                headers=headers,
            ) as response:
                stats.http_version = response.http_version
                stats.ratelimit = {k: v for k, v in response.headers.items() if k.startswith("x-ratelimit-")}
                if response.status_code != 200:
                    message = (await response.aread()).decode(errors="replace")[:600]
                    retry = response.headers.get("retry-after")
                    raise ModelError(response.status_code, message, float(retry) if retry else None)
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    chunks.append((elapsed(), data))
                    if data == "[DONE]":
                        continue  # read to the end so the stream closes cleanly
                    event = json.loads(data)
                    if "error" in event:
                        raise ModelError(200, str(event["error"])[:600])
                    usage = event.get("usage") or (event.get("x_groq") or {}).get("usage")
                    if usage:
                        stats.usage = usage
                    for choice in event.get("choices") or []:
                        stats.finish_reason = choice.get("finish_reason") or stats.finish_reason
                        delta = choice.get("delta") or {}
                        stats.reasoning += delta.get("reasoning") or delta.get("reasoning_content") or ""
                        text = delta.get("content")
                        if not text:
                            continue
                        if stats.first_token_ns is None:
                            stats.first_token_ns = chunks[-1][0]
                        if stats.first_newline_ns is None and "\n" in text:
                            stats.first_newline_ns = chunks[-1][0]
                        stats.text += text
                        yield text
                stats.status = "ok"
                stats.done_ns = elapsed()
                # The model usually ends its last line without a newline. A finished answer is complete,
                # so end the line; a cut-off one stays unterminated and the parser discards it.
                if stats.finish_reason == "stop" and stats.text and not stats.text.endswith("\n"):
                    yield "\n"
        except (ModelError, httpx.HTTPError):
            stats.status = "error"
            raise
        finally:
            self.last_stats = stats
            if call_id:
                self.ledger.finish(
                    call_id,
                    status=stats.status,
                    total_tokens=stats.usage.get("total_tokens"),
                    prompt_tokens=stats.usage.get("prompt_tokens"),
                    completion_tokens=stats.usage.get("completion_tokens"),
                    first_token_ms=_ms(stats.first_token_ns),
                    done_ms=_ms(stats.done_ns),
                )
            if self.record_dir and chunks:
                self._record(req, sent[0], max_tokens, stats, chunks, call_id)
            if self.on_stats:
                self.on_stats(stats)

    def _record(self, req, instruction, max_tokens, stats, chunks, call_id) -> None:
        """Save the raw answer with its timing. The image itself is never written."""
        self.record_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "live": self.live,
            "model": MODEL,
            "request": {
                "purpose": req.purpose,
                "scene": req.scene,
                "step": req.step,
                "instruction": instruction,
                "instruction_normalised": normalise(instruction),
                "image_bytes": len(req.image) if req.image else 0,
                "image_sha256": hashlib.sha256(req.image).hexdigest() if req.image else None,
                "max_tokens": max_tokens,
            },
            "stats": asdict(stats),
            "chunks": chunks,  # [nanoseconds after start, SSE data]
        }
        name = f"{req.scene or req.purpose}-{req.step}-{call_id or stats.t_start_ns}.json"
        (self.record_dir / name.replace("/", "_")).write_text(json.dumps(record))


def _ms(ns: int | None) -> float | None:
    return None if ns is None else round(ns / 1e6, 1)
