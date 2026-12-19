import json

import pytest

from bench import matrix, power, runner


def supply(root, name, kind, **values):
    (root / name).mkdir(parents=True)
    for key, value in {"type": kind, **values}.items():
        (root / name / key).write_text(f"{value}\n")


def test_the_adapter_says_whether_there_is_mains(tmp_path):
    supply(tmp_path, "BAT0", "Battery")
    supply(tmp_path, "ADP1", "Mains", online=0)
    supply(tmp_path, "mouse", "USB", online=1, scope="Device")
    assert not power.on_mains(tmp_path)
    (tmp_path / "ADP1" / "online").write_text("1\n")
    assert power.on_mains(tmp_path)


def test_a_machine_with_no_adapter_listed_is_on_mains(tmp_path):
    assert power.on_mains(tmp_path)


def test_the_check_times_the_decodes(tmp_path):
    heard = []
    state = power.measure(heard.append, "clip", check_s=0.01)
    assert heard and set(heard) == {"clip"} and state.decode_ms >= 0


def test_a_matrix_is_not_taken_up_on_a_machine_that_decodes_at_another_speed(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"machine": {"decode_ms": 300}}))
    matrix.check_resume(tmp_path, power.State(True, 3000, 370))
    for decode_ms in (380, 220):
        with pytest.raises(ValueError, match="more than 25% apart"):
            matrix.check_resume(tmp_path, power.State(True, 3000, decode_ms))


async def test_each_row_has_the_state_it_was_begun_in_and_the_manifest_the_first(tmp_path):
    plan = runner.Matrix("replay", ("ours",), ("link",), 1, 1, "abc", {})
    states = iter([{"power": "battery", "decode_ms": 550}, {"power": "mains", "decode_ms": 300}])

    async def stamp():
        return next(states)

    async def execute(spec, tracer):
        if not tried:
            tried.append(spec)
            raise runner.Disturbed("begun on battery")
        return runner.PageData([], 0, 0, synthetic=True)

    tried: list = []
    rows = await runner.run_matrix(tmp_path, plan, execute, stamp=stamp, machine={"decode_ms": 550})
    assert [(r["status"], r["power"], r["decode_ms"]) for r in rows] == [
        ("discarded", "battery", 550),
        ("synthetic", "mains", 300),
    ]
    assert json.loads((tmp_path / "manifest.json").read_text())["machine"] == {"decode_ms": 550}
    # a later start with another first state still counts as the same matrix
    await runner.run_matrix(tmp_path, plan, execute, machine={"decode_ms": 1})


def test_a_live_matrix_is_refused_on_battery_before_anything_starts(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["matrix", str(tmp_path / "out"), "--day", "1", "--live"])
    monkeypatch.setattr(matrix, "commit", lambda live: "abc")
    monkeypatch.setattr(power, "on_mains", lambda: False)
    monkeypatch.setattr(power, "measure", lambda: pytest.fail("the model was loaded"))
    with pytest.raises(SystemExit, match="battery"):
        matrix.main()
    assert not (tmp_path / "out").exists()
