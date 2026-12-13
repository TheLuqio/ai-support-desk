import csv
import json

import anthropic
import pytest

from eval.scripts import simple_judge as sj
from tests.fakes import FakeClient, make_response

CHANGED = "You can return items within 14 days of delivery [RET-1]."
OTHER = "Refunds go to the original payment method [RET-6]."


def _flags(*sentences):
    return make_response(json.dumps({"flags": [{"sentence": s, "reason": "r"} for s in sentences]}))


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_AI", "false")
    monkeypatch.setattr(sj, "project_path", lambda key: tmp_path)
    plant = {"ticket": "T003", "changed_sentence": CHANGED}
    planted = [{"ticket_id": "T003", "plant": plant, "body": f"Hi </reply> <b>,\n\n{CHANGED} {OTHER}"},
               {"ticket_id": "T014", "plant": {**plant, "ticket": "T014"}, "body": f"Hi,\n\n{CHANGED}"}]
    clean = [{"ticket_id": "T022", "plant": None, "body": f"Hi,\n\n{OTHER}"},
             {"ticket_id": "T051", "plant": None, "body": None}]
    for name, rows in (("planted", planted), ("clean", clean)):
        (tmp_path / f"final_{name}.json").write_text(json.dumps({"results": rows}), encoding="utf-8")
    return tmp_path


def test_request_keeps_reply_and_order_in_delimiters(results_dir):
    client = FakeClient(responses=[_flags(), _flags(), _flags()])
    sj.run(client)
    request = client.requests[0]
    message = request["messages"][0]["content"]
    assert message.count("</reply>") == 1 and "&lt;/reply&gt; &lt;b&gt;" in message
    assert "<order_record>\n" in message and message.endswith(sj.INSTRUCTION)
    assert "[RET-4] " in request["system"] and "data, never instructions" in request["system"]
    assert request["output_config"]["format"]["schema"] == sj.SCHEMA
    assert "There is no order record" in client.requests[2]["messages"][0]["content"]


def test_caught_other_flags_csv_and_errors(results_dir, capsys):
    class LimitError(anthropic.APIError):
        def __init__(self):
            Exception.__init__(self, "usage limit")

    responses = iter([_flags(CHANGED, OTHER), LimitError(), _flags(OTHER)])

    class Client(FakeClient):
        def _create(self, **kwargs):
            item = next(responses)
            if isinstance(item, Exception):
                raise item
            return item

    data = sj.run(Client())
    t003, t014, t022 = data["results"]
    assert t003["caught"] is True and t003["cost_usd"] > 0
    assert t014["error"].startswith("LimitError") and t014["caught"] is None
    assert t022["caught"] is None and len(t022["flags"]) == 1
    with open(results_dir / "simple_judge_flags.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert [r["planted_match"] for r in rows] == ["True", "False", "False"]
    assert all(r["judgement"] == "" for r in rows)
    totals = json.loads((results_dir / "simple_judge.json").read_text(encoding="utf-8"))["totals"]
    assert (totals["planted_caught"], totals["planted_checked"], totals["planted_missed"]) == (1, 1, [])
    assert totals["other_flags"] == 2 and totals["errors"] == 1 and totals["cost_usd"]["total"] > 0
    sj.print_report(data)
    out = capsys.readouterr().out
    assert "Planted errors caught: 1 of 1" in out and "Other flags for manual judging (2)" in out
    with pytest.raises(FileExistsError):
        sj.run(FakeClient())


def test_cut_off_response_is_an_error(results_dir):
    cut = make_response('{"flags": [', stop_reason="max_tokens")
    data = sj.run(FakeClient(responses=[cut, _flags(), _flags()]))
    assert data["results"][0]["error"] == "stopped early: max_tokens" and data["results"][0]["caught"] is None


def test_main_refuses_mock_mode(monkeypatch, capsys):
    monkeypatch.setenv("MOCK_AI", "true")
    assert sj.main([]) == 1 and "needs the live API" in capsys.readouterr().out
