import evdev
import pytest
from evdev import ecodes as E

from deskpilot.execute.input import (
    Opener,
    TakeoverMonitor,
    UInputDevice,
    UnsupportedScreen,
    char_keys,
    combo_keys,
    screen_size,
)


class FakeUInput:
    def __init__(self):
        self.events = []

    def write(self, kind, code, value):
        self.events.append((kind, code, value))

    def syn(self):
        self.events.append("syn")

    def keys(self):
        return [(e[1], e[2]) for e in self.events if e != "syn" and e[0] == E.EV_KEY]


def device():
    pointer, keyboard = FakeUInput(), FakeUInput()
    return UInputDevice(pointer=pointer, keyboard=keyboard, key_delay_s=0), pointer, keyboard


async def test_every_move_changes_both_axes_before_the_target():
    dev, pointer, _ = device()
    await dev.move(0, 0)
    await dev.move(5000, -3)
    values = [e[2] for e in pointer.events if e != "syn"]
    assert values == [1, 1, 0, 0, 1918, 1, 1919, 0]


async def test_pointer_position_is_in_screen_pixels_or_unknown():
    async def query(what):
        return {"x": 10, "y": 20} if what == "cursorpos" else [{"scale": 2}]

    async def broken(_):
        raise OSError

    pointer, keyboard = FakeUInput(), FakeUInput()
    assert await UInputDevice(pointer=pointer, keyboard=keyboard, query=query).position() == (20, 40)
    assert await UInputDevice(pointer=pointer, keyboard=keyboard, query=broken).position() is None


async def test_scroll_down_and_right_are_positive():
    dev, pointer, _ = device()
    await dev.scroll(2, 3)
    assert pointer.events == [(E.EV_REL, E.REL_HWHEEL, 2), (E.EV_REL, E.REL_WHEEL, -3), "syn"]


async def test_combo_releases_in_reverse_order():
    dev, _, keyboard = device()
    await dev.key("ctrl+shift+t")
    order = [E.KEY_LEFTCTRL, E.KEY_LEFTSHIFT, E.KEY_T]
    assert keyboard.keys() == [(c, 1) for c in order] + [(c, 0) for c in reversed(order)]


async def test_text_that_cannot_be_typed_sends_nothing():
    dev, _, keyboard = device()
    with pytest.raises(ValueError):
        await dev.text("abé")
    assert keyboard.events == []


def test_characters_and_key_names():
    assert char_keys("a") == (E.KEY_A, False)
    assert char_keys("A") == (E.KEY_A, True)
    assert char_keys("?") == (E.KEY_SLASH, True)
    assert char_keys("\n") == (E.KEY_ENTER, False)
    assert combo_keys("ctrl+l") == [E.KEY_LEFTCTRL, E.KEY_L]
    with pytest.raises(ValueError):
        combo_keys("ctrl+nonsense")


class FakeKeyboard:
    def __init__(self, presses):
        self.events = [
            evdev.InputEvent(int(t), round(t % 1 * 1e6), E.EV_KEY, code, v) for t, code, v in presses
        ]

    def read_one(self):
        return self.events.pop(0) if self.events else None


def kills(presses):
    fired = []
    monitor = TakeoverMonitor(on_kill=lambda: fired.append(1))
    monitor._devices["kb"] = FakeKeyboard(presses)
    monitor._drain("kb")
    return len(fired)


def test_escape_twice_quickly_is_the_kill_switch():
    esc = E.KEY_ESC
    assert kills([(10.0, esc, 1), (10.05, esc, 0), (10.3, esc, 1)]) == 1
    assert kills([(10.0, esc, 1), (10.9, esc, 1)]) == 1
    assert kills([(10.0, esc, 1), (11.2, esc, 1)]) == 0
    assert kills([(10.0, esc, 1), (10.25, esc, 2), (10.3, esc, 2)]) == 0  # held down
    assert kills([(10.0, esc, 1), (10.2, E.KEY_A, 1), (11.9, esc, 1)]) == 0
    assert kills([(10.0, esc, 1), (10.2, esc, 1), (10.3, esc, 1)]) == 1


def test_every_escape_press_is_reported_with_its_gap():
    gaps = []
    monitor = TakeoverMonitor()
    monitor.on_escape = gaps.append
    monitor._devices["kb"] = FakeKeyboard([(10.0, E.KEY_ESC, 1), (10.1, E.KEY_ESC, 2), (11.5, E.KEY_ESC, 1)])
    monitor._drain("kb")
    assert gaps == [None, pytest.approx(1.5)]


def test_no_input_seen_yet():
    assert TakeoverMonitor().last_input_ns() is None


async def test_opener_allows_only_listed_apps_and_web_addresses():
    seen = []

    async def navigate(url):
        seen.append(url)

    opener = Opener(navigate)
    await opener.goto("example.org/a")
    for url in ("file:///etc/passwd", "javascript://x"):
        with pytest.raises(ValueError):
            await opener.goto(url)
    with pytest.raises(ValueError):
        await opener.open_app("terminal")
    assert seen == ["https://example.org/a"]


MONITOR = {"width": 2560, "height": 1440, "scale": 1.0, "transform": 0, "x": 0, "y": 0}


def monitors(*found):
    async def query(_):
        return list(found)

    return query


async def test_screen_size_comes_from_the_compositor():
    assert await screen_size(monitors(MONITOR)) == (2560, 1440)


@pytest.mark.parametrize(
    "found",
    [(), (MONITOR, MONITOR), (MONITOR | {"scale": 1.5},), (MONITOR | {"transform": 1},),
     (MONITOR | {"x": 1920},)],
)  # fmt: skip
async def test_a_layout_where_clicks_could_miss_is_refused(found):
    with pytest.raises(UnsupportedScreen):
        await screen_size(monitors(*found))
