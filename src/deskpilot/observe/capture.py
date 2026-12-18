"""Capture of one window: desktop portal ScreenCast -> PipeWire -> a one-slot GStreamer appsink.

Only the chosen window is ever in a frame: no other window, panel or notification.
The compositor sends a frame when something changes, so a quiet window is silent.
"""

from __future__ import annotations

import asyncio
import os
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import gi
import numpy as np
from dbus_next import Message, MessageType, Variant
from dbus_next.aio import MessageBus

gi.require_version("Gst", "1.0")
gi.require_version("GstApp", "1.0")
from gi.repository import Gst, GstApp  # noqa: E402, F401

PORTAL = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
SCREENCAST = "org.freedesktop.portal.ScreenCast"
TOKEN_FILE = Path(
    os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"), "deskpilot", "screencast-window-token"
)

SOURCE_WINDOW = 2
CURSOR_HIDDEN = 1
PERSIST_UNTIL_REVOKED = 2


class CaptureError(RuntimeError):
    pass


@dataclass(frozen=True, eq=False)
class Frame:
    seq: int
    t_capture_ns: int  # time.monotonic_ns() at which the frame entered the pipeline, not when it was drawn
    t_arrival_ns: int
    pixels: np.ndarray  # read-only (height, width, 4) BGRx
    stream: int = 0  # changes when the stream is restarted, broken or resized

    @property
    def width(self) -> int:
        return self.pixels.shape[1]

    @property
    def height(self) -> int:
        return self.pixels.shape[0]


def _copy_pixels(sample: Gst.Sample) -> np.ndarray:
    """Copy out of the PipeWire buffer. The pool is small: holding on to buffers stalls the stream."""
    caps = sample.get_caps().get_structure(0)
    width, height = caps.get_value("width"), caps.get_value("height")
    buf = sample.get_buffer()
    ok, info = buf.map(Gst.MapFlags.READ)
    if not ok:
        raise CaptureError("cannot map frame buffer")
    try:
        stride = info.size // height
        rows = np.frombuffer(info.data, np.uint8, stride * height).reshape(height, stride)
        pixels = rows[:, : width * 4].reshape(height, width, 4).copy()
    finally:
        buf.unmap(info)
    pixels.flags.writeable = False
    return pixels


class _Portal:
    """The request/response dance of the ScreenCast portal."""

    def __init__(self, bus: MessageBus) -> None:
        self.bus = bus
        self.sender = bus.unique_name[1:].replace(".", "_")

    async def call(self, member: str, signature: str, body: list, unix_fds: bool = False) -> Message:
        reply = await self.bus.call(
            Message(
                destination=PORTAL,
                path=PORTAL_PATH,
                interface=SCREENCAST,
                member=member,
                signature=signature,
                body=body,
            )
        )
        if reply.message_type == MessageType.ERROR:
            raise CaptureError(f"{member}: {reply.error_name} {reply.body}")
        return reply

    async def request(self, member: str, signature: str, args: list, options: dict, wait_s: float) -> dict:
        token = "dp" + secrets.token_hex(6)
        path = f"{PORTAL_PATH}/request/{self.sender}/{token}"
        response: asyncio.Future = asyncio.get_running_loop().create_future()

        def on_message(msg: Message) -> None:
            if msg.path == path and msg.member == "Response" and not response.done():
                response.set_result(msg.body)

        self.bus.add_message_handler(on_message)
        try:
            options = {**options, "handle_token": Variant("s", token)}
            await self.call(member, signature, [*args, options])
            code, results = await asyncio.wait_for(response, wait_s)
        finally:
            self.bus.remove_message_handler(on_message)
        if code != 0:
            raise CaptureError(f"{member}: refused or cancelled (code {code})")
        return results


class ScreenCapture:
    """Holds the newest frame only. `await start()`, then read `latest` or `await next_frame()`."""

    def __init__(self, token_file: Path = TOKEN_FILE, idle_fps: float = 5.0) -> None:
        self.token_file = token_file
        self.idle_fps = idle_fps
        self._interval_s = 1 / idle_fps  # 0 while a goal is active
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.latest: Frame | None = None
        self.restorable = False  # True if the next start() will not show the share prompt
        self._seq = 0
        self.stream = 0
        self._size: tuple[int, int] | None = None
        self._bus: MessageBus | None = None
        self._pipeline: Gst.Pipeline | None = None
        self._fd = -1
        self._loop: asyncio.AbstractEventLoop | None = None
        self._new = asyncio.Event()
        self._lock = threading.Lock()

    async def start(self, prompt_timeout: float = 600.0) -> None:
        """Open the session. Without a saved token the user has to approve the share prompt once."""
        self._loop = asyncio.get_running_loop()
        self._bus = await MessageBus(negotiate_unix_fd=True).connect()
        await self._bus.call(
            Message(
                destination="org.freedesktop.DBus",
                path="/org/freedesktop/DBus",
                interface="org.freedesktop.DBus",
                member="AddMatch",
                signature="s",
                body=["type='signal',interface='org.freedesktop.portal.Request',member='Response'"],
            )
        )
        portal = _Portal(self._bus)
        session_token = Variant("s", "dp" + secrets.token_hex(6))
        created = await portal.request(
            "CreateSession", "a{sv}", [], {"session_handle_token": session_token}, 10
        )
        session = created["session_handle"].value

        options = {
            "types": Variant("u", SOURCE_WINDOW),
            "multiple": Variant("b", False),
            "cursor_mode": Variant("u", CURSOR_HIDDEN),
            "persist_mode": Variant("u", PERSIST_UNTIL_REVOKED),
        }
        if self.token_file.exists():
            options["restore_token"] = Variant("s", self.token_file.read_text().strip())
        # xdg-desktop-portal-hyprland shows its share prompt during SelectSources, not Start.
        await portal.request("SelectSources", "oa{sv}", [session], options, prompt_timeout)
        started = await portal.request("Start", "osa{sv}", [session, ""], {}, prompt_timeout)
        self.restorable = "restore_token" in started
        if self.restorable:
            self.token_file.parent.mkdir(parents=True, exist_ok=True)
            self.token_file.touch(mode=0o600)
            self.token_file.write_text(started["restore_token"].value)
        node_id = started["streams"].value[0][0]

        reply = await portal.call("OpenPipeWireRemote", "oa{sv}", [session, {}])
        self._fd = reply.unix_fds[reply.body[0]]
        self.stream += 1
        self._start_pipeline(node_id)

    def _start_pipeline(self, node_id: int) -> None:
        Gst.init(None)
        self._pipeline = Gst.parse_launch(
            f"pipewiresrc fd={self._fd} path={node_id} do-timestamp=true ! video/x-raw "
            "! videoconvert name=convert "
            "! video/x-raw,format=BGRx "
            "! appsink name=sink max-buffers=1 drop=true sync=false"
        )
        if self._pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise CaptureError("pipeline did not start")
        sink = self._pipeline.get_by_name("sink")
        self._thread = threading.Thread(target=self._pull, args=(sink,), daemon=True)
        self._thread.start()

    def set_active(self, active: bool) -> None:
        """Full rate while a goal is active, `idle_fps` otherwise."""
        self._interval_s = 0 if active else 1 / self.idle_fps
        self._wake.set()

    def _pull(self, sink) -> None:
        # The sink keeps only the newest frame, so pausing between pulls skips frames in the middle
        # of a burst but never loses the last one.
        bus = self._pipeline.get_bus() if self._pipeline else None
        while not self._stop.is_set():
            if bus and bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS):
                self.stream += 1  # the window closed or sharing was stopped
            sample = sink.emit("try-pull-sample", 100 * Gst.MSECOND)
            if sample is None:
                continue
            started = time.monotonic()
            self._on_sample(sample)
            del sample  # holding buffers stalls the stream
            self._wake.clear()
            if (pause := self._interval_s - (time.monotonic() - started)) > 0:
                self._wake.wait(pause)

    def _on_sample(self, sample: Gst.Sample) -> None:
        now = time.monotonic_ns()
        pts = sample.get_buffer().pts
        clock = self._pipeline.get_clock()
        age = 0
        if clock is not None and pts != Gst.CLOCK_TIME_NONE:
            age = max(0, clock.get_time() - self._pipeline.get_base_time() - pts)
        pixels = _copy_pixels(sample)
        with self._lock:
            size = (pixels.shape[1], pixels.shape[0])
            if self._size not in (None, size):
                self.stream += 1
            self._size = size
            self._seq += 1
            self.latest = Frame(self._seq, now - age, now, pixels, self.stream)
        self._loop.call_soon_threadsafe(self._new.set)

    async def next_frame(self, after_seq: int = 0) -> Frame:
        while self.latest is None or self.latest.seq <= after_seq:
            self._new.clear()
            if self.latest is not None and self.latest.seq > after_seq:
                break
            await self._new.wait()
        return self.latest

    async def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            await asyncio.to_thread(self._thread.join, 1)
            self._thread = None
        if self._pipeline is not None:
            self._pipeline.set_state(Gst.State.NULL)
            self._pipeline = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
        if self._bus is not None:
            self._bus.disconnect()
            self._bus = None
