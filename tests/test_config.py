import pytest

from pipeline.config import is_mock


@pytest.mark.parametrize("value, expected", [(None, True), ("true", True), ("1", True),
                                             ("false", False), ("no", False)])
def test_mock_mode_is_the_default(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("MOCK_AI", raising=False)
    else:
        monkeypatch.setenv("MOCK_AI", value)
    assert is_mock() is expected
