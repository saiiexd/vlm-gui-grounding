from screenagent.actions import build_prompt, format_click, is_hit, parse_click


def test_roundtrip():
    assert parse_click(format_click(0.25, 0.5)) == (0.25, 0.5)


def test_parse_inside_other_text():
    assert parse_click("Sure. click(x=.3, y = 0.75) done") == (0.3, 0.75)


def test_parse_failure_is_none():
    assert parse_click("I cannot see a button") is None
    assert parse_click("click(0.3, 0.7)") is None


def test_hit_rule():
    box = [0.1, 0.1, 0.2, 0.2]
    assert is_hit((0.15, 0.15), box)
    assert is_hit((0.1, 0.2), box)  # the edge counts
    assert not is_hit((0.21, 0.15), box)
    assert not is_hit(None, box)


def test_prompt_is_stable():
    assert build_prompt(" close this window ").startswith("close this window\n")
