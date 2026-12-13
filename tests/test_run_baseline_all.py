import json

import pytest

from eval.scripts import run_baseline_all
from pipeline.costs import estimate_cost
from tests.fakes import FakeClient


def test_estimate_cost():
    assert estimate_cost("claude-sonnet-5-5", 1_000_000, 1_000_000) == pytest.approx(12.0)
    assert estimate_cost("unknown-model", 10, 10) is None


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_AI", "false")
    monkeypatch.setattr(run_baseline_all, "project_path", lambda key: tmp_path)
    return tmp_path


def test_run_saves_every_ticket_with_usage(results_dir):
    data = run_baseline_all.run("test_run", limit=3, client=FakeClient(input_tokens=3000, output_tokens=500))
    saved = json.loads((results_dir / "test_run.json").read_text(encoding="utf-8"))
    assert saved == data and len(saved["results"]) == 3 and saved["run"]["finished_at"]
    assert saved["results"][0]["ticket"]["id"] == "T001" and saved["results"][0]["draft"]["input_tokens"] == 3000
    totals = saved["totals"]
    assert (totals["input_tokens"], totals["output_tokens"], totals["drafts_ok"]) == (9000, 1500, 3)
    assert totals["estimated_cost_usd"] == pytest.approx(round((9000 * 2 + 1500 * 10) / 1e6, 4))


def test_run_counts_warnings_and_refuses_to_overwrite(results_dir):
    data = run_baseline_all.run("cut", limit=2, client=FakeClient(stop_reason="max_tokens"))
    assert data["totals"]["drafts_with_warning"] == 2 and data["totals"]["drafts_ok"] == 0
    with pytest.raises(FileExistsError):
        run_baseline_all.run("cut", limit=1, client=FakeClient())
