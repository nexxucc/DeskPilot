"""Read-only queries over Hyprland's IPC socket."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any


async def query(command: str) -> Any:
    """`command` is a hyprctl query such as "clients", "monitors" or "activewindow"."""
    path = f"{os.environ['XDG_RUNTIME_DIR']}/hypr/{os.environ['HYPRLAND_INSTANCE_SIGNATURE']}/.socket.sock"
    reader, writer = await asyncio.open_unix_connection(path)
    try:
        writer.write(f"j/{command}".encode())
        await writer.drain()
        return json.loads(await reader.read())
    finally:
        writer.close()
