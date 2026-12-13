import csv
import json
from collections import Counter

import anthropic
import pytest

from eval.scripts import final_eval as fe
from pipeline.run import VerifiedReply
from pipeline.shop_data import get_ticket, load_tickets

IDS = [t["id"] for t in load_tickets()[:12]]


def _body(tid):
    return (f"Hi,\n\nYou can return items within 30 days of delivery [RET-1]. "
            f"Refunds go to the original payment method [RET-6].\n\nThanks for writing ({tid}).")


def _run2(no_cite=()):
    results = []
    for tid in IDS:
        body = "Hi, a colleague will get back to you." if tid in no_cite else _body(tid)
        results.append({"ticket": get_ticket(tid), "error": None,
                        "draft": {"body": body, "warning": None, "model": "claude-sonnet-5-5",
                                  "input_tokens": 4000, "output_tokens": 700, "latency_s": 5.0}})
    return {"results": results}


def _planted(n=6):
    items = []
    for i, tid in enumerate(IDS[:n]):
        items.append({"ticket": tid, "type": fe.TYPES[i % 6],
                      "original_sentence": "You can return items within 30 days of delivery [RET-1].",
                      "changed_sentence": "You can return items within 14 days of delivery [RET-1]."})
    return {"_label": fe.PLANTED_LABEL, "planted": items, "clean": IDS[n:]}


def _claim(sentence, label, model_label=None, reason="r", notes=()):
    return {"sentence": sentence, "label": label, "model_label": model_label or label,
            "reason": reason, "notes": list(notes)}


CHANGED = "You can return items within 14 days of delivery [RET-1]."


def test_pick_is_deterministic_spreads_types_and_skips_replies_without_citations():
    run2 = _run2(no_cite=IDS[:3])
    a = fe.pick(run2, n=6)
    assert a == fe.pick(run2, n=6) and a["_label"].startswith("Synthetic test data")
    picked = {p["ticket"] for p in a["planted"]}
    assert not picked & set(IDS[:3]) and set(a["clean"]) == set(IDS) - picked
    assert all(p["cited_sentences"] for p in a["planted"])
    assert Counter(p["type"] for p in fe.pick(_run2(), n=12)["planted"]) == {t: 2 for t in fe.TYPES}
    assert fe.check_planted(_planted(), _run2(), n=6) == ([], [])


@pytest.mark.parametrize("change, message", [
    ({"original_sentence": "Not in the reply [RET-1]."}, "occurs 0 times"),
    ({"changed_sentence": "You can return items within 14 days of delivery [RET-2]."}, "citation tags changed"),
    ({"changed_sentence": "You can return items within 14 days [RET-1]. We pay the label."}, "more than one sentence"),
    ({"changed_sentence": "You can return items within 30 days of delivery [RET-1]."}, "unchanged"),
    ({"type": "wrong_amount"}, "not spread evenly"),
])
def test_check_rejects_bad_plants(change, message):
    planted = _planted()
    planted["planted"][1].update(change)
    errors, _ = fe.check_planted(planted, _run2(), n=6)
    assert any(message in e for e in errors), errors


def test_check_warns_about_numbers_not_in_the_sources():
    planted = _planted()
    planted["planted"][1]["changed_sentence"] = "You can return items within 37 days of delivery [RET-1]."
    errors, warnings = fe.check_planted(planted, _run2(), n=6)
    assert errors == [] and any("37" in w for w in warnings)


def test_planted_body_changes_exactly_one_sentence():
    body = _body("T001")
    new = fe.planted_body(body, _planted()["planted"][0])
    assert new != body and CHANGED in new
    assert new.replace(CHANGED, "") == body.replace(_planted()["planted"][0]["original_sentence"], "")


def _plant(**extra):
    return {"ticket": "T001", "type": "wrong_deadline_length", "original_sentence": "x",
            "changed_sentence": CHANGED, **extra}


def test_classify_caught_with_correction_and_mechanism():
    verified = {"claims": [_claim(CHANGED, "contradicted", reason="length differs")],
                "changes": [{"action": "corrected", "old": CHANGED,
                             "new": "You can return items within 30 days of delivery [RET-1]."}]}
    item = fe.classify(_plant(), verified)
    assert item["outcome"] == "caught" and item["mechanism"] == "model"
    assert item["action"] == "corrected" and "30 days" in item["final_sentence"]
    assert item["reason"] == "length differs"


@pytest.mark.parametrize("reason, notes, expected", [
    ("length differs: '14' vs '30'", (), "field"),
    ("other differs: 'x' vs 'y'", ("field 'other': same set to False (today ...)",), "window"),
    ("today (2026-12-07) does not fit return_window_end (2026-11-06)", (), "window"),
    ("'14' is not in any quote or the order lines", (), "number"),
    ("quote not found in [RET-1]", (), "quote"),
])
def test_mechanism_of_code_checks(reason, notes, expected):
    claim = _claim(CHANGED, "contradicted", model_label="supported", reason=reason, notes=notes)
    assert fe.mechanism(claim) == expected


def test_classify_unverified_only_and_missed():
    unverified = fe.classify(_plant(), {"claims": [_claim(CHANGED, "unverified", "supported", "please double-check")],
                                        "changes": []})
    assert unverified["outcome"] == "unverified_only" and unverified["reason"] == "please double-check"

    supported = fe.classify(_plant(), {"claims": [_claim(CHANGED, "supported", reason="fine")], "changes": []})
    assert supported["outcome"] == "missed" and supported["note"] == "labelled supported"
    assert supported["reason"] == "fine"

    uncovered = fe.classify(_plant(), {"claims": [_claim("Refunds go to the original payment method [RET-6].",
                                                         "supported")], "changes": []})
    assert uncovered["outcome"] == "missed" and "no claim covered" in uncovered["note"]


def test_covers_matches_trimmed_claim_sentences():
    assert fe.covers("You can return items within 14 days of delivery", CHANGED)
    assert not fe.covers("Refunds go to the original payment method [RET-6].", CHANGED)


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(fe, "project_path", lambda key: tmp_path / "planted.json"
                        if key == "planted_errors" else tmp_path)
    return tmp_path


def _fake_verify(ticket, body, client):
    claims = []
    if CHANGED in body:
        claims.append({**_claim(CHANGED, "contradicted", reason="length differs"), "corrected_sentence": None})
    if ticket["id"] == IDS[7]:
        claims.append(_claim("Refunds go to the original payment method [RET-6].", "unsupported",
                             model_label="supported", reason="'6' is not in any quote"))
    changes = [{"action": "handover", "old": CHANGED, "new": "I can't confirm the deadline right now.",
                "claims": ["x"], "labels": ["contradicted"]}] if CHANGED in body else []
    stages = {"verifier": {"model": "claude-sonnet-5-5", "input_tokens": 6000, "output_tokens": 3000,
                           "latency_s": 20.0, "estimated_cost_usd": 0.042}}
    if changes:
        stages["recheck"] = {"model": "claude-sonnet-5-5", "input_tokens": 6000, "output_tokens": 1000,
                             "latency_s": 10.0, "estimated_cost_usd": 0.022}
    status = "rewritten" if claims else "verified"
    return VerifiedReply(body, status, [], claims, None, "done", changes, stages)


def test_verify_report_and_charts(results_dir, monkeypatch):
    monkeypatch.setattr(fe, "verify_and_rewrite", _fake_verify)
    run2, planted = _run2(), _planted()
    out = fe.verify_sets(run2, planted, client=object())
    assert (results_dir / "final_planted.json").exists() and (results_dir / "final_clean.json").exists()
    assert all(CHANGED in r["body"] for r in out["planted"]["results"])
    assert all(CHANGED not in r["body"] for r in out["clean"]["results"])
    with pytest.raises(FileExistsError):
        fe.verify_sets(run2, planted, client=object())

    report = fe.build_report(out["planted"], out["clean"])
    assert report["planted"]["total"] == {"caught": 6, "unverified_only": 0, "missed": 0}
    assert report["planted"]["mechanisms"] == {"model": 6}
    assert all(i["action"] == "handover" for i in report["planted"]["items"])
    assert [f["ticket"] for f in report["clean"]["flags"]] == [IDS[7]]
    assert report["status"]["planted"] == {"rewritten": 6}

    costs = report["cost_latency"]["planted"]["summary"]
    assert costs["verifier_cost_usd"]["mean"] == pytest.approx(0.064)
    assert costs["verifier_latency_s"]["mean"] == pytest.approx(30.0)
    assert costs["drafter_latency_s"]["total"] == pytest.approx(30.0)
    assert len(report["review_notes"]) == len(IDS)

    fe.write_clean_csv(results_dir / "flags.csv", out["clean"]["results"])
    with open(results_dir / "flags.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert [r["label"] for r in rows] == ["unsupported"] and rows[0]["my_judgement"] == ""

    paths = fe.make_charts(json.loads(json.dumps(report)), results_dir)
    assert [p.name for p in paths] == ["final_outcomes.png", "final_status.png", "final_cost_latency.png"]
    assert all(p.stat().st_size > 1000 for p in paths)


def test_live_stages_refuse_mock_mode(capsys):
    assert fe.main(["draft"]) == 1
    assert fe.main(["verify"]) == 1
    assert "MOCK_AI is on" in capsys.readouterr().out


def test_retry_errors_reruns_only_failed_tickets_and_report_counts_completed(results_dir, monkeypatch):
    class LimitError(anthropic.APIError):
        def __init__(self):
            Exception.__init__(self, "You have reached your specified API usage limits.")

    failing = {IDS[8], IDS[9]}
    calls = []

    def flaky(ticket, body, client):
        calls.append(ticket["id"])
        if ticket["id"] in failing:
            raise LimitError()
        return _fake_verify(ticket, body, client)

    monkeypatch.setattr(fe, "verify_and_rewrite", flaky)
    run2, planted = _run2(), _planted()
    out = fe.verify_sets(run2, planted, client=object())
    assert [r["ticket_id"] for r in out["clean"]["results"] if r["error"]] == [IDS[8], IDS[9]]

    report = fe.build_report(out["planted"], out["clean"])
    assert report["completed"]["clean"]["text"] == "4 of 6 clean replies"
    assert report["completed"]["planted"]["text"] == "6 of 6 planted replies"
    assert {m["ticket"]: m["reason"] for m in report["not_run"]} == {
        IDS[8]: "not run (API limit)", IDS[9]: "not run (API limit)"}
    assert sum(report["status"]["clean"].values()) == 4
    assert len(report["cost_latency"]["clean"]["per_ticket"]) == 4
    assert report["totals"]["clean"]["tickets"] == 4
    assert len(fe.make_charts(report, results_dir)) == 3

    failing.clear()
    calls.clear()
    retried = fe.verify_sets(run2, planted, client=object(), retry_errors=True)
    assert calls == [IDS[8], IDS[9]]
    assert [r["ticket_id"] for r in retried["clean"]["results"]] == IDS[6:]
    assert not any(r["error"] for r in retried["clean"]["results"])
    assert retried["clean"]["run"]["retries"][0]["tickets"] == 2
    assert fe.build_report(retried["planted"], retried["clean"])["not_run"] == []
