"""The element provider against a real headless browser. Window placement is faked."""

import asyncio
import base64
import io
import os
import secrets
import shutil
import signal
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from deskpilot.observe import elements_cdp
from deskpilot.observe.elements_cdp import CdpElements, Placement, place
from deskpilot.observe.privacy import COLOURS, GRID, shows_pattern
from deskpilot.state import Rect

BROWSER = next(filter(None, map(shutil.which, ("brave-origin", "brave", "chromium"))), None)

PAGE = """<!doctype html><title>test page</title>
<style>button,input,a,div,iframe{position:absolute}</style>
<button id=save style="left:40px;top:40px;width:120px;height:32px">Save</button>
<button disabled style="left:200px;top:40px">Delete</button>
<input type=search aria-label="Search mail" style="left:40px;top:120px">
<input type=password placeholder="Password" style="left:300px;top:120px">
<button style="left:300px;top:200px;width:120px;height:32px">Hidden under</button>
<div style="left:290px;top:190px;width:200px;height:80px;background:#ccc"></div>
<div id=host style="left:40px;top:300px"></div>
<iframe style="left:40px;top:360px;width:300px;height:100px;border:0"
        srcdoc="<textarea aria-label=Note></textarea>"></iframe>
<script>host.attachShadow({mode:'open'}).innerHTML='<button>In shadow</button>'</script>
"""


@pytest.fixture
async def browser(tmp_path):
    if BROWSER is None:
        pytest.skip("no Chromium-based browser installed")
    page = tmp_path / "page.html"
    page.write_text(PAGE)
    profile = tmp_path / "profile"
    process = await asyncio.create_subprocess_exec(
        BROWSER, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={profile}",
        "--no-first-run", "about:blank",
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )  # fmt: skip
    port_file = profile / "DevToolsActivePort"
    try:
        await _until(lambda: port_file.exists() and "\n" in port_file.read_text(), 20)
        provider = CdpElements(int(port_file.read_text().split()[0]))

        async def placement(view):
            return Placement((100.0, 50.0), True)

        provider._placement = placement
        # a new profile may open the browser's own start page instead of the address given
        for attempt in range(100):
            if any(el.name == "Note" for el in await _try_list(provider)):
                break
            if attempt % 20 == 0:
                try:
                    await provider.goto(page.as_uri())
                except Exception:  # no tab yet
                    pass
            await asyncio.sleep(0.05)
        yield provider
        await provider.close()
    finally:
        # the command can be a wrapper script: end the whole group, not only the script
        os.killpg(process.pid, signal.SIGTERM)
        await asyncio.wait_for(process.wait(), 10)


async def _until(ready, seconds):
    for _ in range(int(seconds / 0.05)):
        if ready():
            return
        await asyncio.sleep(0.05)
    raise TimeoutError("browser did not start")


async def _try_list(provider):
    try:
        return await provider.list()
    except Exception:  # still loading
        return ()


async def test_list_locate_and_focus(browser):
    elements = {el.name: el for el in await browser.list()}
    assert set(elements) == {"Save", "Delete", "Search mail", "Password", "In shadow", "Note"}
    save = elements["Save"]
    assert (save.role, save.rect.x, save.rect.y, save.rect.w, save.rect.h) == ("button", 140, 90, 120, 32)
    assert not elements["Delete"].enabled
    assert elements["Search mail"].role == "searchbox" and elements["Search mail"].editable
    assert {el.name: el.id for el in await browser.list()}["Save"] == save.id

    browser._tab = None  # what a tab switch does: the next call has to find the tab again
    assert {el.name: el.id for el in await browser.list()}["Save"] == save.id
    assert (await browser.locate(save)).status == "same"
    assert (await browser.locate(replace(save, name="Other"))).status == "gone"

    async def js(code):
        await browser._tab.call("Runtime.evaluate", expression=code)

    await js("save.style.left='60px'")
    moved = await browser.locate(save)
    assert (moved.status, moved.rect.x) == ("moved", 160)
    await js("save.textContent='Delete all'")
    assert (await browser.locate(save)).status == "gone"

    # a headless page has no window focus of its own
    await browser._tab.call("Emulation.setFocusEmulationEnabled", enabled=True)
    await js("document.querySelector('[type=search]').focus()")
    assert (await browser.focused()).name == "Search mail"
    await js("const p=document.querySelector('[type=password]'); p.value='hunter2'; p.focus()")
    focused = await browser.focused()
    assert focused.name == "Password" and "hunter2" not in focused.fp
    await js("document.querySelector('iframe').contentDocument.querySelector('textarea').focus()")
    assert (await browser.focused()).name == "Note"

    await js("location.reload()")
    await asyncio.sleep(0.5)
    assert (await browser.locate(save)).status == "gone"


def _normal(number: int) -> dict:
    return {"id": number, "address": f"0x{number}00", "name": str(number), "type": "normal"}


_SCRATCH = {"address": "0xabc", "name": "special:scratchpad", "type": "special"}  # no "id"
_NONE_SHOWN = {"address": "", "name": "", "type": ""}


def _monitor(special: dict | None = _NONE_SHOWN) -> dict:
    monitor = {"id": 0, "scale": 1, "activeWorkspace": _normal(2)}
    return monitor if special is None else monitor | {"specialWorkspace": special}


@pytest.mark.parametrize(
    ("special", "covers"),
    [(_NONE_SHOWN, False), (_SCRATCH, True), (None, False)],
    ids=["scratchpad hidden", "scratchpad shown", "no special key"],
)
def test_a_scratchpad_window_covers_only_while_its_workspace_is_shown(special, covers):
    view = {"title": "test page", "inner": [800, 500], "dpr": 1}

    def client(address, pid, workspace):
        return {"address": address, "pid": pid, "title": "test page", "workspace": workspace, "monitor": 0,
                "at": [60, 10], "size": [800, 600], "floating": False, "fullscreen": 0}  # fmt: skip

    clients = [client("a", 7, _normal(2)), client("s", 9, _SCRATCH)]
    seen = place(clients, [_monitor(special)], {"address": "a"}, 7, view)
    assert bool(seen.above) is covers and not seen.blocked


def test_placement_needs_a_visible_window_and_knows_what_floats_above():
    view = {"title": "test page", "inner": [1800, 900], "dpr": 1}

    def client(address, pid, workspace, floating=False, at=(60, 10), size=(1850, 1000)):
        return {
            "address": address,
            "pid": pid,
            "title": "test page - Brave",
            "workspace": _normal(workspace),
            "monitor": 0,
            "at": list(at),
            "size": list(size),
            "floating": floating,
            "fullscreen": 0,
        }

    monitors = [_monitor()]
    other = client("b", 9, 2, floating=True, at=(100, 100), size=(200, 200))
    seen = place([client("a", 7, 2), other], monitors, {"address": "b"}, 7, view)
    assert seen.origin == (85.0, 110.0) and not seen.focused and seen.above[0].w == 200
    assert place([client("a", 7, 3)], monitors, {}, 7, view) is None


async def test_a_point_is_reached_only_inside_the_uncovered_window():
    provider = CdpElements(0)
    seen = Placement((60.0, 90.0), True, (Rect(100, 100, 200, 200),), Rect(60, 10, 800, 600))

    async def run(_):
        return {}

    async def placement(_):
        return seen

    provider._run, provider._placement = run, placement
    assert await provider.on_screen(440, 490) == (500, 500)
    assert await provider.on_screen(90, 140) is None  # under the floating window
    assert await provider.on_screen(900, 10) is None  # beyond the window
    assert await provider.reaches(500, 500)
    assert not await provider.reaches(150, 150) and not await provider.reaches(20, 500)
    seen = replace(seen, above=(), blocked=True)
    assert not await provider.reaches(500, 500) and await provider.on_screen(440, 490) is None
    seen = None
    assert not await provider.reaches(500, 500) and await provider.on_screen(440, 490) is None


@pytest.mark.parametrize("fullscreen", [1, 2], ids=["maximised", "fullscreen"])
async def test_a_fullscreen_neighbour_covers_everything(fullscreen):
    view = {"title": "test page", "inner": [800, 500], "dpr": 1, "doc": "d"}

    def client(address, pid, **extra):
        return {"address": address, "pid": pid, "title": "test page", "workspace": _normal(2), "monitor": 0,
                "at": [60, 10], "size": [800, 600], "floating": False, "fullscreen": 0} | extra  # fmt: skip

    monitors = [_monitor()]
    clients = [client("a", 7), client("b", 9, fullscreen=fullscreen)]
    covered = place(clients, monitors, {"address": "a"}, 7, view)
    assert covered.blocked and not covered.focused

    element = {"n": 1, "role": "button", "name": "Save", "path": "", "editable": False,
               "status": "same", "rect": [10, 10, 50, 20]}  # fmt: skip
    provider = CdpElements(0)

    async def run(expression):
        return view | {"elements": [element], "element": element}

    async def placement(_):
        return covered

    provider._run, provider._placement = run, placement
    assert await provider.list() == () and await provider.focused() is None
    assert not await provider.reaches(100, 100) and await provider.on_screen(40, 90) is None
    before = provider._element(view, element, replace(covered, blocked=False))
    assert (await provider.locate(before)).status == "covered"


async def test_the_drawn_pattern_is_what_the_check_looks_for(browser):
    cells = [secrets.choice(COLOURS) for _ in range(GRID * GRID)]

    async def shot():
        data = (await browser._tab.call("Page.captureScreenshot"))["data"]
        image = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
        return np.asarray(image)[:, :, ::-1]  # as a BGR(x) frame

    page = await browser.show_pattern([f"rgb{c}" for c in cells], GRID)
    assert shows_pattern(await shot(), page, cells)  # although the page styles every div
    await browser.clear_pattern()
    assert not shows_pattern(await shot(), page, cells)


@pytest.mark.parametrize(
    "first_tab, opened",
    [("chrome://brave-origin-startup/", True), ("https://example.test/", False)],
)
async def test_the_address_is_opened_in_front_of_a_start_page_only(monkeypatch, first_tab, opened):
    calls = []

    class Session:
        async def call(self, method, **params):
            calls.append((method, params))
            return {"targetId": "t1"}

        async def close(self):
            pass

    async def open_session(url):
        return Session()

    def get_json(port, path):
        if path == "/json/version":
            return {"webSocketDebuggerUrl": "ws://browser"}
        return [{"type": "page", "url": first_tab}]

    monkeypatch.setattr(elements_cdp, "_get_json", get_json)
    monkeypatch.setattr(elements_cdp.CdpSession, "open", open_session)
    assert await elements_cdp.open_in_front(1, "https://page.test/", settle_s=0) is opened
    expected = [
        ("Target.createTarget", {"url": "https://page.test/"}),
        ("Target.activateTarget", {"targetId": "t1"}),
    ]
    assert calls == (expected if opened else [])
