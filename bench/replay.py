"""Local stand-in for the model API: recorded answers, delays drawn from measured live calls.

The program differs only by base URL. It names the recording it wants in the `x-replay-key` header
(`scene/step/normalised instruction`, URL-quoted). A key with no recording is an HTTP 404, never an answer.
Delays depend only on (seed, key, how often that key was asked), so two systems compared with one seed get
the same answers and timing whatever order they make their calls in.

Not modelled: connection set-up, upload time on a slow link and rate limits. Claims about warm versus new
connections need live runs.

    python -m bench.replay delays data/fixtures/probe --out data/fixtures/replay-delays.json
    python -m bench.replay serve data/fixtures --delays data/fixtures/replay-delays.json --seed 1
"""

import argparse
import json
import random
import select
import socket
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

Key = tuple[str, int, str]  # scene, step, normalised instruction
MODES = ("image", "text")
# Only plain calls are pooled: warm-ups, warmed and late-body calls are measured under other conditions.
DELAY_PURPOSES = frozenset({"p0-2-image", "p0-2-text"})
_FINISH_WARM = json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}]})


@dataclass(frozen=True)
class Recording:
    path: str
    purpose: str
    mode: str
    synthetic: bool
    events: tuple[tuple[int, str], ...]  # (ns after start, SSE data without "data: ")
    first_token_ns: int | None
    done_ns: int | None
    recorded_on: str


def _content(data: str) -> str:
    if data == "[DONE]":
        return ""
    return "".join((c.get("delta") or {}).get("content") or "" for c in json.loads(data).get("choices") or [])


def load_recordings(root: str | Path) -> dict[Key, list[Recording]]:
    """Every usable recording below `root`: successful live calls, and files marked `synthetic`."""
    found: dict[Key, list[Recording]] = defaultdict(list)
    for path in sorted(Path(root).rglob("*.json")):
        raw = json.loads(path.read_text())
        if not isinstance(raw, dict) or "chunks" not in raw:
            continue
        synthetic = bool(raw.get("synthetic"))
        stats, request = raw.get("stats", {}), raw["request"]
        if not synthetic and (not raw.get("live") or stats.get("status") != "ok"):
            continue
        key = (request["scene"], int(request["step"]), request["instruction_normalised"])
        found[key].append(
            Recording(
                path=str(path),
                purpose=request.get("purpose", ""),
                mode="image" if request.get("image_bytes") else "text",
                synthetic=synthetic,
                events=tuple((int(t), d) for t, d in raw["chunks"]),
                first_token_ns=stats.get("first_token_ns"),
                done_ns=stats.get("done_ns"),
                recorded_on=date.fromtimestamp(path.stat().st_mtime).isoformat(),
            )
        )
    return dict(found)


def synthetic_recording(text: str) -> Recording:
    """A hand-made answer in the form of a recorded one, one event per few characters."""
    pieces = [text[i : i + 4] for i in range(0, len(text), 4)]
    events = [json.dumps({"choices": [{"delta": {"content": p}}]}) for p in pieces]
    events += [json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}), "[DONE]"]
    return Recording("", "synthetic", "any", True, tuple((0, e) for e in events), None, None, "")


def build_delays(recordings: dict[Key, list[Recording]]) -> dict:
    """Pooled samples from live calls, in nanoseconds, with where they came from."""
    ttft: dict[str, list[int]] = {m: [] for m in MODES}
    gaps: list[int] = []
    tails: list[int] = []
    dates: set[str] = set()
    for rec in (r for group in recordings.values() for r in group):
        if rec.synthetic or rec.purpose not in DELAY_PURPOSES or rec.first_token_ns is None:
            continue
        times = [t for t, d in rec.events if _content(d)]
        ttft[rec.mode].append(rec.first_token_ns)
        gaps += [b - a for a, b in zip(times, times[1:], strict=False)]
        if rec.done_ns is not None and times:
            tails.append(max(0, rec.done_ns - times[-1]))
        dates.add(rec.recorded_on)
    return {
        "source": {
            "purposes": sorted(DELAY_PURPOSES),
            "n": {m: len(v) for m, v in ttft.items()},
            "gaps": len(gaps),
            "dates": sorted(dates),
        },
        "ttft_ns": {m: sorted(v) for m, v in ttft.items()},
        "gap_ns": sorted(gaps),
        "tail_ns": sorted(tails),
    }


def draw(delays: dict, seed: int, key: Key, occurrence: int, mode: str, tokens: int):
    """(time to first token, gaps between the following tokens, time from last token to end), in ns."""
    rng = random.Random(f"{seed}|{key[0]}|{key[1]}|{key[2]}|{occurrence}")

    def pick(samples: list[int], what: str) -> int:
        u = rng.random()
        if not samples:
            raise ValueError(f"no measured samples for {what}")
        return samples[int(u * len(samples))]

    first = pick(delays["ttft_ns"][mode], f"first token, {mode}")
    gaps = [pick(delays["gap_ns"], "token gaps") for _ in range(max(0, tokens - 1))]
    return first, gaps, pick(delays["tail_ns"], "stream end")


class ReplayServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # A client dropping a kept-alive connection is normal; anything else is still printed.
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)

    def __init__(
        self,
        recordings: dict[Key, list[Recording]],
        delays: dict,
        seed: int = 0,
        allow_synthetic: bool = False,
        port: int = 0,
        answer: Callable[[Key, str], str | None] | None = None,
    ) -> None:
        super().__init__(("127.0.0.1", port), _Handler)
        self.recordings = {
            k: kept
            for k, v in recordings.items()
            if (kept := [r for r in v if allow_synthetic or not r.synthetic])
        }
        # End-to-end checks only: an answer made from the request's text, always marked synthetic.
        self.answer = answer if allow_synthetic else None
        self.delays = delays
        self.seed = seed
        self.log: list[dict] = []  # one entry per answered or refused call
        self._asked: dict[Key, int] = defaultdict(int)
        self._lock = threading.Lock()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/openai/v1"

    def reset(self, seed: int) -> None:
        """Start a new run: forget how often each key was asked."""
        with self._lock:
            self.seed = seed
            self._asked.clear()
            self.log.clear()

    def take(self, key: Key) -> tuple[Recording | None, int]:
        with self._lock:
            options = self.recordings.get(key)
            if not options:
                return None, 0
            n = self._asked[key]
            self._asked[key] = n + 1
            return options[(self.seed + n) % len(options)], n

    def start(self) -> "ReplayServer":
        threading.Thread(target=self.serve_forever, name="replay", daemon=True).start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


class _Handler(BaseHTTPRequestHandler):
    server: ReplayServer
    protocol_version = "HTTP/1.1"  # keep the connection warm between calls, like the real API
    disable_nagle_algorithm = True

    def log_message(self, *args) -> None:
        pass

    def _json(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _refuse(self, status: int, message: str, key: Key | None) -> None:
        self.server.log.append({"key": key, "status": status, "error": message})
        self._json(status, {"error": {"message": message}})

    def do_GET(self) -> None:
        self._json(200, {"object": "list", "data": []})

    def _body(self) -> bytes:
        if self.headers.get("Transfer-Encoding", "").lower() != "chunked":
            return self.rfile.read(int(self.headers.get("Content-Length", 0)))
        parts = []
        while size := int(self.rfile.readline().split(b";")[0], 16):
            parts.append(self.rfile.read(size))
            self.rfile.readline()
        self.rfile.readline()
        return b"".join(parts)

    def do_POST(self) -> None:
        body = json.loads(self._body())
        started = time.monotonic_ns()
        parts = unquote(self.headers.get("x-replay-key", "")).split("/", 2)
        if len(parts) != 3 or not parts[1].isdigit():
            self._refuse(400, "missing or malformed x-replay-key", None)
            return
        key = (parts[0], int(parts[1]), parts[2])
        content = body["messages"][-1]["content"]
        mode = "image" if any(p.get("type") == "image_url" for p in content) else "text"
        warm = body.get("max_completion_tokens") == 1
        if self.server.answer:
            parts_of = (
                content if isinstance(content, list) else [{"text": content}]
            )  # text-only calls send a string
            text = self.server.answer(key, "\n".join(p.get("text", "") for p in parts_of))
            if text is not None:
                self.server.recordings[key] = [synthetic_recording(text)]
        rec, occurrence = self.server.take(key)
        if rec is None:
            self._refuse(404, f"no recording for {key}", key)
            return
        # A warm-up's answer is thrown away, so it gets an empty one.
        events = [_FINISH_WARM, "[DONE]"] if warm else [d for _, d in rec.events]
        tokens = [i for i, d in enumerate(events) if _content(d)]
        try:
            first, gaps, tail = draw(self.server.delays, self.server.seed, key, occurrence, mode, len(tokens))
        except ValueError as error:
            self._refuse(500, str(error), key)
            return
        # Everything before the first token leaves with it; what follows the last one leaves after `tail`.
        due = []
        t = started + first
        for i in range(len(events)):
            if tokens and i > tokens[0] and i <= tokens[-1] and i in tokens:
                t += gaps[tokens.index(i) - 1]
            elif tokens and i == tokens[-1] + 1:
                t += tail
            due.append(t)
        entry = {
            "key": key,
            "status": 200,
            "mode": mode,
            "recorded_mode": rec.mode,
            "synthetic": rec.synthetic,
            "recording": rec.path,
            "first_token_ns": first,
            "tokens_sent": 0,
            "cancelled": False,
        }
        self.server.log.append(entry)
        self._stream(events, due, set(tokens), entry)

    def _stream(self, events: list[str], due: list[int], tokens: set[int], entry: dict) -> None:
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for i, (data, when) in enumerate(zip(events, due, strict=True)):
                if self._hung_up_before(when):
                    raise ConnectionResetError
                line = f"data: {data}\n\n".encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                entry["tokens_sent"] += i in tokens
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            entry["cancelled"] = True
            self.close_connection = True

    def _hung_up_before(self, deadline_ns: int) -> bool:
        """Sleep until the deadline, returning early if the client closes the connection."""
        while (left := (deadline_ns - time.monotonic_ns()) / 1e9) > 0:
            if select.select([self.connection], [], [], left)[0]:
                if not self.connection.recv(1, socket.MSG_PEEK):
                    return True
                time.sleep(left)  # unexpected extra bytes: stop watching and just wait
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    build = sub.add_parser("delays")
    build.add_argument("recordings", type=Path)
    build.add_argument("--out", type=Path, required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("recordings", type=Path)
    serve.add_argument("--delays", type=Path, required=True)
    serve.add_argument("--seed", type=int, default=0)
    serve.add_argument("--port", type=int, default=8766)
    serve.add_argument("--allow-synthetic", action="store_true", help="failure tests only")
    args = parser.parse_args()
    recordings = load_recordings(args.recordings)
    if args.cmd == "delays":
        delays = build_delays(recordings)
        args.out.write_text(json.dumps(delays))
        print(json.dumps(delays["source"]))
        return
    server = ReplayServer(
        recordings, json.loads(args.delays.read_text()), args.seed, args.allow_synthetic, args.port
    )
    print(f"{server.base_url}  ({len(server.recordings)} keys)")
    server.serve_forever()


if __name__ == "__main__":
    main()
