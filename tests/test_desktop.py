import asyncio
from dataclasses import dataclass, field

import pytest

from bench.desktop import readers, stage
from bench.desktop.judge import judge
from bench.desktop.tasks import TASKS, TREE


@dataclass
class N:
    role: str = "x"
    name: str = ""
    value: str = ""
    kids: list = field(default_factory=list)
    cells: dict = field(default_factory=dict)

    def text(self):
        return self.value

    def children(self):
        return iter(self.kids)

    def cell(self, row, col):
        return self.cells.get((row, col), "")


def test_there_are_eight_tasks_and_two_of_them_disturb_the_window():
    assert len(TASKS) == 8
    assert {t.id for t in TASKS.values() if t.disturb} == {"calc-covered", "files-moved"}
    assert {t.kind for t in TASKS.values()} == {"single", "cross"}
    assert all(t.goal != t.begin for t in TASKS.values())


def test_a_run_that_reaches_the_goal_through_normal_steps_is_a_success():
    task = TASKS["calc-times"]
    series = [(1, ""), (2, "12"), (3, "12×9"), (4, "108")]  # "12×9" is typed, not yet equal
    v = judge(series, task.begin, task.goal, task.step_ok)
    assert (v.outcome, v.correct_t_ns, v.wrong, v.extra) == ("success", 4, 0, 0)


def test_a_wrong_result_is_a_failure_and_counts_wrong():
    task = TASKS["calc-times"]
    v = judge([(1, ""), (2, "12"), (3, "21"), (4, "21,000x")], task.begin, task.goal, task.step_ok)
    assert v.outcome == "fail" and v.wrong == 2  # neither "21" nor "21,000x" is on the way to 12×9


def test_moving_on_after_the_goal_is_extra_not_wrong():
    v = judge([(1, "Workspace"), (2, "Reports"), (3, "Notes")], "Workspace", "Reports")
    assert v.outcome == "fail" and v.extra == 1 and v.wrong == 1
    v = judge([(1, "Workspace"), (2, "Reports"), (3, "Notes"), (4, "Reports")], "Workspace", "Reports")
    assert v.outcome == "success" and v.correct_t_ns == 4 and v.extra == 2


def test_nothing_done_is_nothing_and_unreadable_moments_are_skipped():
    assert judge([(1, ""), (2, None), (3, "")], "", "42").outcome == "nothing"
    assert judge([(1, None), (2, "42"), (3, None)], "", "42").outcome == "success"


def test_calculator_display_is_the_last_filled_text_field():
    app = N("application", kids=[N("text", value=""), N("panel", kids=[N("text", value="108")])])
    assert readers.calculator_display(app) == "108"
    assert readers.calculator_display(N("application", kids=[N("text")])) == ""


async def test_the_folder_is_the_title_of_our_own_window_and_no_other(tmp_path):
    hypr = FakeHypr()
    hypr.exec("nautilus --new-window")
    hypr.windows[0] = readers.Window("0x1", 1001, "org.gnome.Nautilus", title="private")
    desktop = stage.Desktop(hypr, tmp_path)
    run = await desktop.prepare(TASKS["files-open"], "r7")
    mine = hypr.windows[-1]
    hypr.windows[-1] = readers.Window(mine.address, mine.pid, mine.cls, title="Reports")
    assert desktop.read(run) == "Reports"


def test_a_sheet_cell_is_read_from_the_table():
    sheet = N("table", cells={(0, 0): " 42 "})
    app = N("application", kids=[N("frame", kids=[sheet])])
    assert readers.sheet_cell(app) == "42"


def test_the_typed_line_is_what_follows_the_prompt_and_a_run_line_never_reads_as_typed():
    assert readers.command_line("$ \n$ hello world\n\n") == "<ran>"  # two prompts: a line was run
    assert readers.command_line("$ hello world") == "hello world"
    assert readers.command_line("$ hello world\nsh: hello: not found\n$") == "<ran>"
    assert readers.command_line("$ hello world\nsh: hello: not found") == "<ran>"
    assert readers.command_line("") == "" and readers.command_line("$ ") == ""


def test_the_active_window_is_named_only_for_known_apps():
    W = readers.Window
    assert readers.active_state(W("a", 5, "org.gnome.Calculator"), set()) == "calculator"
    assert readers.active_state(W("a", 7, "brave-browser"), {7}) == "browser"
    assert readers.active_state(W("a", 9, "libreoffice-calc"), set()) == "calc"
    assert readers.active_state(W("a", 9, "secret-chat-app"), set()) == "other"
    assert readers.active_state(None, set()) == "none"


def test_the_tree_is_made_inside_its_root_only(tmp_path):
    root = stage.make_tree(tmp_path / "Workspace")
    assert (root / "Projects" / "Reports").is_dir() and (root / "Archive" / "Old").is_dir()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Workspace"]
    assert set(TREE) == {"Projects", "Archive"}


class FakeHypr:
    """A compositor with a list of windows; `exec` creates the window of the command asked for."""

    def __init__(self):
        self.windows, self.log, self.n, self.front = [], [], 0, None

    def exec(self, command):
        self.log.append(("exec", command))
        cls = {
            "gnome-calculator": "org.gnome.Calculator",
            "nautilus": "org.gnome.Nautilus",
            "kitty": "kitty",
            "soffice": "libreoffice-calc",
        }[command.split()[0]]
        self.n += 1
        self.windows.append(readers.Window(f"0x{self.n}", 1000 + self.n, cls, (10, 20), (300, 400)))

    def clients(self):
        return list(self.windows)

    def active(self):
        return next((w for w in self.windows if w.address == self.front), None)

    def move(self, address, x, y):
        self.log.append(("move", address, x, y))

    def cover(self, cover, over, rect):
        self.log.append(("cover", cover, over.address, rect))

    def focus(self, address):
        self.front = address

    def close_window(self, address):
        self.log.append(("close", address))


async def test_a_run_is_prepared_read_scored_and_cleaned_up(tmp_path, monkeypatch):
    hypr = FakeHypr()
    killed = []
    monkeypatch.setattr(stage, "_kill", killed.append)
    desktop = stage.Desktop(hypr, tmp_path)
    shown = iter(["", "12", "12×9", "108", "108"])
    desktop.read = lambda run: next(shown, "108")
    task = TASKS["calc-times"]

    async def act(run):
        assert run.windows["calculator"].cls == "org.gnome.Calculator"
        assert (run.dir / "Workspace" / "Projects" / "Reports").is_dir()
        await asyncio.sleep(0.4)

    verdict, series = await stage.run_task(desktop, task, "r1", act)
    assert verdict.outcome == "success" and verdict.wrong == 0
    assert killed == [1001]
    assert not list(tmp_path.glob("dp-r1-*"))  # the temporary folder is gone


async def test_a_window_the_agent_opened_is_closed_but_one_from_before_is_not(tmp_path, monkeypatch):
    hypr = FakeHypr()
    hypr.exec("kitty --listen")  # the user's own window, there before the run
    killed = []
    monkeypatch.setattr(stage, "_kill", killed.append)
    desktop = stage.Desktop(hypr, tmp_path)
    desktop.read = lambda run: "browser"

    async def act(run):
        hypr.exec("gnome-calculator")  # opened by the agent
        await asyncio.sleep(0.1)

    await stage.run_task(desktop, TASKS["open-calculator"], "r2", act)
    assert killed == [1002]


async def test_moving_and_covering_use_the_window_the_task_is_about(tmp_path):
    hypr = FakeHypr()
    desktop = stage.Desktop(hypr, tmp_path)
    run = await desktop.prepare(TASKS["files-moved"], "r3")
    await desktop.disturb(run, "move")
    assert hypr.log[-1] == ("move", "0x1", 40, 40)
    cover_run = await desktop.prepare(TASKS["calc-covered"], "r4")
    task = asyncio.create_task(desktop.disturb(cover_run, "cover"))
    await task
    assert hypr.log[-1] == ("cover", "0x3", "0x2", (10, 20, 300, 400))


async def test_a_window_that_never_appears_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "START_TIMEOUT_S", 0.3)

    class Silent(FakeHypr):
        def exec(self, command):
            self.log.append(("exec", command))

    desktop = stage.Desktop(Silent(), tmp_path)
    with pytest.raises(TimeoutError):
        await desktop.prepare(TASKS["calc-times"], "r5")


async def test_a_window_of_a_process_the_user_already_had_is_closed_by_address_not_by_pid(
    tmp_path, monkeypatch
):
    hypr = FakeHypr()
    hypr.exec("nautilus --new-window")  # the user's Files window
    mine = []
    monkeypatch.setattr(stage, "_kill", mine.append)
    desktop = stage.Desktop(hypr, tmp_path)
    run = await desktop.prepare(TASKS["files-open"], "r6")
    hypr.windows[-1] = readers.Window(hypr.windows[-1].address, 1001, "org.gnome.Nautilus")  # same process
    desktop.close(run)
    assert mine == [] and hypr.log[-1] == ("close", "0x2")


async def test_a_second_calculator_is_refused_because_it_would_only_raise_the_first(tmp_path):
    hypr = FakeHypr()
    hypr.exec("gnome-calculator")
    with pytest.raises(RuntimeError, match="already open"):
        await stage.Desktop(hypr, tmp_path).prepare(TASKS["calc-times"], "r8")
