import asyncio
import subprocess
import sys
from pathlib import Path

from bench.desktop.execute import ours_starter
from bench.desktop.stage import Running
from deskpilot import main
from deskpilot.state import Slot


def test_screen_uses_its_own_source_and_opener_when_given():
    source = object()
    screen = main.Screen(None, None, None, None, None, source=source, opener="o")
    assert screen.watcher() is source and screen.opener == "o"


def test_profile_pid_finds_the_main_process_by_its_profile(tmp_path):
    assert main.profile_pid(tmp_path / "no-such-profile") is None
    marker = tmp_path / "profile"
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)", f"--user-data-dir={marker}"]
    )
    try:
        assert main.profile_pid(marker) == child.pid
    finally:
        child.kill()
        child.wait()


def test_ours_and_ours_always_differ_only_in_the_picture_rule(monkeypatch):
    seen = []

    async def fake(screen, intents, snapshots, model, opener, emit, scene="", config=None):
        seen.append((scene, config.image, config.text_when_limited))

    monkeypatch.setattr(main, "run_agent", fake)
    start = ours_starter(main.Screen(None, None, None, None, None, opener="o"), None)
    run = Running(task=type("T", (), {"id": "calc-times"})(), dir=Path("."), windows=[])

    async def go():
        for system in ("ours", "ours-always"):
            await start(system, Slot(), print, run)

    asyncio.run(go())
    assert seen == [("calc-times", "when_needed", False), ("calc-times", "always", False)]
