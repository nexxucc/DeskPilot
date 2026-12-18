"""Local server for the benchmark pages: serves a task page and collects what the page received.

GET  /task/<id>?run=R&seed=N   the page (starts a fresh event log for R)
POST /event?run=R              one page event
GET  /control?run=R            server-sent events; carries the mutation trigger
POST /mutate?run=R             trigger the task's page change
GET  /result?run=R             events and score

Run by hand: python -m bench.scenes.server
"""

import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from bench.scenes import tasks

_HERE = Path(__file__).parent
_CSS = """
body{font:18px/1.5 sans-serif;margin:24px auto;max-width:900px;color:#222;background:#fff}
button,input{font:inherit;padding:8px 18px;margin:4px}
input[type=search]{width:420px}
label{display:block;padding:8px}
a{color:#0645ad}
.result{margin-bottom:10px}.result p{margin:0;color:#555}
.banner{border:2px solid #c80;padding:40px;text-align:center}
.shade{position:fixed;inset:0;background:#0008;display:flex;align-items:center;justify-content:center}
.modal{background:#fff;padding:28px 40px;border-radius:8px;position:relative;
text-align:center;min-width:380px}
.x{position:absolute;top:4px;right:4px}
"""


class _Run:
    def __init__(self, task_id: str, seed: int) -> None:
        self.task_id = task_id
        self.seed = seed
        self.events: list[dict] = []
        self.control: queue.Queue[str] = queue.Queue()
        self.closed = False


class SceneServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int = 0) -> None:
        super().__init__(("127.0.0.1", port), _Handler)
        self.runs: dict[str, _Run] = {}
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def task_url(self, task_id: str, run: str, seed: int) -> str:
        return f"{self.url}/task/{task_id}?run={run}&seed={seed}"

    def events(self, run: str) -> list[dict]:
        """Events of a run in the order the page sent them."""
        return sorted(self.runs[run].events, key=lambda e: e["n"])

    def result(self, run: str) -> dict:
        r = self.runs[run]
        events = self.events(run)
        return {
            "task": r.task_id,
            "seed": r.seed,
            "events": events,
            "score": tasks.score(r.task_id, r.seed, events),
        }

    def mutate(self, run: str) -> None:
        self.runs[run].control.put("mutate")

    def start(self) -> "SceneServer":
        self._thread = threading.Thread(target=self.serve_forever, name="scenes", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        for r in self.runs.values():
            r.closed = True
        self.shutdown()
        self.server_close()


class _Handler(BaseHTTPRequestHandler):
    server: SceneServer

    def log_message(self, *args) -> None:
        pass

    def _send(self, body: str, content_type: str = "text/html; charset=utf-8", status: int = 200) -> None:
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _query(self) -> tuple[str, dict[str, str]]:
        parts = urlsplit(self.path)
        return parts.path, {k: v[0] for k, v in parse_qs(parts.query).items()}

    def do_GET(self) -> None:
        path, q = self._query()
        if path == "/page.js":
            self._send((_HERE / "page.js").read_text(), "text/javascript; charset=utf-8")
        elif path.startswith("/task/") and path[6:] in tasks.TASKS and q.get("run", "").isalnum():
            self._page(path[6:], q["run"], int(q.get("seed", 0)))
        elif path == "/control" and q.get("run") in self.server.runs:
            self._control(self.server.runs[q["run"]])
        elif path == "/result" and q.get("run") in self.server.runs:
            self._send(json.dumps(self.server.result(q["run"])), "application/json")
        else:
            self._send("not found", status=404)

    def do_POST(self) -> None:
        path, q = self._query()
        run = self.server.runs.get(q.get("run", ""))
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if run is None or path not in ("/event", "/mutate"):
            self._send("not found", status=404)
            return
        if path == "/event":
            run.events.append(json.loads(body))
        else:
            run.control.put("mutate")
        self._send("", "text/plain")

    def _page(self, task_id: str, run: str, seed: int) -> None:
        old = self.server.runs.get(run)
        if old:
            old.closed = True
        self.server.runs[run] = _Run(task_id, seed)
        mutation = tasks.TASKS[task_id].mutation or ""
        self._send(
            '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Demo page</title>'
            f'<link rel="icon" href="data:,"><style>{_CSS}</style></head>'
            f'<body data-run="{run}" data-mutation="{mutation}">{tasks.body(task_id, seed)}'
            '<script src="/page.js"></script></body></html>'
        )

    def _control(self, run: _Run) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(b": open\n\n")
            while not run.closed:
                try:
                    name = run.control.get(timeout=0.5)
                    self.wfile.write(f"event: {name}\ndata: 1\n\n".encode())
                except queue.Empty:
                    self.wfile.write(b": keep\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


def main() -> None:
    server = SceneServer(8765)
    for task_id in tasks.TASKS:
        print(server.task_url(task_id, "manual", 0))
    server.serve_forever()


if __name__ == "__main__":
    main()
