import pytest

from ov_local.stream import parse_question, session_limits


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("0|Tell me when the door opens", (0.0, "Tell me when the door opens")),
        (" 12.5 | a | b ", (12.5, "a | b")),
        ("3|门打开时提醒我", (3.0, "门打开时提醒我")),
    ],
)
def test_parse_question(spec, expected):
    assert parse_question(spec) == expected


@pytest.mark.parametrize(
    "spec", ["no pipe", "|text", "x|text", "-1|text", "5|  ", "nan|q"]
)
def test_parse_question_errors(spec):
    with pytest.raises(ValueError):
        parse_question(spec)


def test_session_limits():
    assert session_limits("frames", 30) == (96, 64)
    assert session_limits("frames", None) == (96, 64)
    assert session_limits("codec", 60) == (None, None)
    assert session_limits("codec", 600) == (192, 128)
    assert session_limits("codec", None) == (192, 128)
    assert session_limits("codec", 600, p_canvases=2) == (288, 192)
