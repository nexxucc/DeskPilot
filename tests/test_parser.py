import pytest

from deskpilot.infer.parser import LineParser, Parsed, Unparsed, parse_line


@pytest.mark.parametrize(
    ("line", "verb", "args", "target"),
    [
        ("click e17", "click", (), "e17"),
        ("dblclick e2", "dblclick", (), "e2"),
        ('type e4 "say \\"hi\\" \\\\ ok"', "type", ('say "hi" \\ ok',), "e4"),
        ("key ctrl+l", "key", ("ctrl+l",), None),
        ("scroll down", "scroll", ("down", 3), None),
        ("scroll up e3 5", "scroll", ("up", 5), "e3"),
        ("scroll left 2", "scroll", ("left", 2), None),
        ('open "files"', "open", ("files",), None),
        ('goto "https://example.com/a b"', "goto", ("https://example.com/a b",), None),
        ("click_xy 640 360", "click_xy", (640, 360), None),
        ("done\r", "done", (), None),
    ],
)
def test_commands(line, verb, args, target):
    parsed = parse_line(line)
    assert isinstance(parsed, Parsed)
    assert (parsed.verb, parsed.args, parsed.target) == (verb, args, target)


@pytest.mark.parametrize(
    "line",
    [
        "Sure, I will click it.",
        "click",
        "click Reply",
        "click e1 e2",
        "type e4 hello",
        'type e4 "a\\nb"',
        'goto "file:///etc/passwd"',
        "click_xy 1280 10",
        "done now",
        "`click e1`",
    ],
)
def test_never_guesses(line):
    assert isinstance(parse_line(line), Unparsed)


def test_line_split_across_chunks():
    parser = LineParser()
    assert parser.feed("cli") == []
    assert parser.feed("ck e1") == []
    (first,) = parser.feed('7\ntype e4 "a')
    assert first.target == "e17"
    (second,) = parser.feed('b"\n\n')
    assert second.args == ("ab",)


def test_cut_off_last_line_is_not_a_command():
    parser = LineParser()
    assert [p.line for p in parser.feed("click e1\nclick e1")] == ["click e1"]
    assert parser.partial == "click e1"


@pytest.mark.parametrize(
    ("line", "target", "args"),
    [
        ("click <e6>", "e6", ()),
        ('type <e4> "a<b>"', "e4", ("a<b>",)),
        ("scroll down <e3> 2", "e3", ("down", 2)),
    ],
)
def test_one_pair_of_angle_brackets_around_an_id_is_accepted(line, target, args):
    got = parse_line(line)
    assert (got.target, got.args) == (target, args)
    assert got.line == line.replace(f"<{target}>", target)


@pytest.mark.parametrize(
    ("line", "target", "args"),
    [
        ("click a1", "a1", ()),
        ("dblclick a3", "a3", ()),
        ('type a12 "hi"', "a12", ("hi",)),
        ("scroll down a7 5", "a7", ("down", 5)),
        ("click <a2>", "a2", ()),
    ],
)
def test_desktop_ids_with_an_a_are_accepted(line, target, args):
    got = parse_line(line)
    assert (got.target, got.args) == (target, args)


@pytest.mark.parametrize("line", ["click b1", "click ea1", "click a", "click A1", "click a1x", "click a 1"])
def test_only_e_and_a_ids(line):
    assert isinstance(parse_line(line), Unparsed)


@pytest.mark.parametrize("line", ["click <e6", "click e6>", "click <<e6>>", "click < e6 >", "click [e6]"])
def test_nothing_looser_than_that(line):
    assert isinstance(parse_line(line), Unparsed)
