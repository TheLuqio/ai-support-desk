import pytest


@pytest.fixture(autouse=True)
def mock_mode(monkeypatch):
    monkeypatch.setenv("MOCK_AI", "true")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
