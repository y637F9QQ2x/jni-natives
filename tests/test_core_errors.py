from __future__ import annotations

import pytest

from jni_natives.core.errors import AnalysisCancelled, LimitError, ParseError


def test_parse_error_keeps_the_message_and_the_offset():
    error = ParseError("bad header", 0x40)
    assert error.message == "bad header" and error.offset == 0x40
    assert str(error) == "bad header (at 0x40)"


def test_parse_error_without_an_offset():
    error = ParseError("truncated")
    assert error.offset is None and str(error) == "truncated"


def test_limit_error_is_a_parse_error():
    error = LimitError("too many", 8)
    assert isinstance(error, ParseError) and str(error) == "too many (at 0x8)"
    with pytest.raises(ParseError):
        raise error


def test_cancellation_is_not_a_parse_error():
    assert not issubclass(AnalysisCancelled, ParseError)
    with pytest.raises(AnalysisCancelled, match="stop"):
        raise AnalysisCancelled("stop")
