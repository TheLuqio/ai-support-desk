import json

import pytest

import app as app_module
from app import create_app, db
from app.data import compare, friendly_problem, friendly_reason, load_saved, sentences, strip_citations
from pipeline.run import TicketResult

DISCLOSURE = "This reply was written with the help of an AI assistant and checked by a member of our support team."

DRAFT_T001 = ("Hi Giulia,\n\nYour order was dispatched on 2 December 2026 [ORDER]. "
              "Deliveries to Italy take 1-2 working days [SHIP-3].\n\nKind regards,\nSupport")
FIXED_T001 = ("Hi Giulia,\n\nYour order was dispatched on 2 December 2026 [ORDER]. "
              "Deliveries to Italy usually take 3-6 working days after dispatch [SHIP-3].\n\n"
              "Kind regards,\nSupport")
PLANT = {"ticket": "T001", "type": "wrong_deadline_length",
         "original_sentence": "Deliveries to Italy take 3-6 working days [SHIP-3].",
         "changed_sentence": "Deliveries to Italy take 1-2 working days [SHIP-3]."}


def _claim(sentence, label, reason="", quotes=None, notes=None):
    return {"sentence": sentence, "topic": "delivery time", "label": label, "reason": reason,
            "quotes": quotes or [], "notes": notes or []}


def _verified(final, status, claims, changes=(), problems=(), recheck=None):
    return {"final_body": f"{final}\n\n{DISCLOSURE}", "status": status, "claims": claims,
            "changes": list(changes), "problems": list(problems),
            "recheck_claims": recheck, "recheck_status": "done" if recheck is not None else "skipped: no changes"}


@pytest.fixture
def results_dir(tmp_path):
    d = tmp_path / "results"
    d.mkdir()
    run2 = {"_label": "test fixture", "results": [
        {"ticket": {"id": t}, "draft": {"subject": f"Re {t}", "body": f"Draft for {t}.", "agent_note": None}}
        for t in ("T001", "T002", "T003")]}
    t001 = _verified(FIXED_T001, "rewritten", [
        _claim("Your order was dispatched on 2 December 2026 [ORDER].", "supported",
               quotes=[{"tag": "ORDER", "text": "shipped_date: 2026-12-02"}]),
        _claim("Deliveries to Italy take 1-2 working days [SHIP-3].", "contradicted",
               reason="SHIP-3 says 3-6 working days for other EU countries.",
               quotes=[{"tag": "SHIP-3", "text": "Other EU countries: 3-6 working days"}]),
        _claim("Kind regards", "unverified", reason="'2' is not in any quote or the order lines"),
    ], changes=[{"action": "corrected", "old": "Deliveries to Italy take 1-2 working days [SHIP-3].",
                 "new": "Deliveries to Italy usually take 3-6 working days after dispatch [SHIP-3].",
                 "claims": ["delivery time"], "labels": ["contradicted"]}], recheck=[])
    t002 = _verified("Draft for T002.", "verified", [_claim("Draft for T002.", "supported")])
    (d / "baseline_run2.json").write_text(json.dumps(run2), encoding="utf-8")
    (d / "final_planted.json").write_text(json.dumps({"results": [
        {"ticket_id": "T001", "plant": PLANT, "body": DRAFT_T001, "verified": t001, "error": None}]}),
        encoding="utf-8")
    (d / "final_clean.json").write_text(json.dumps({"results": [
        {"ticket_id": "T002", "plant": None, "body": "Draft for T002.", "verified": t002, "error": None},
        {"ticket_id": "T003", "plant": None, "body": "Draft for T003.", "verified": None,
         "error": "BadRequestError: You have reached your specified API usage limits."}]}),
        encoding="utf-8")
    return d


@pytest.fixture
def client(tmp_path, results_dir):
    return create_app({"TESTING": True, "DATABASE": str(tmp_path / "test.db"),
                       "RESULTS_DIR": str(results_dir)}).test_client()


def _page(client, url="/"):
    response = client.get(url)
    assert response.status_code == 200
    return response.get_data(as_text=True)


def test_list_shows_status_badges_and_labels(client):
    html = _page(client)
    assert 'st-rewritten">Corrected by checker' in html
    assert 'st-verified">OK to send' in html
    assert 'st-not_run">Not checked yet' in html
    assert "badge" not in html
    assert "test: planted error" in html
    assert "answerable" in html


def test_status_filter(client):
    html = _page(client, "/?status=verified")
    assert ">T002</strong>" in html and ">T001</strong>" not in html
    assert ">T002</strong>" not in _page(client, "/?status=planted")
    assert "OK to send (1)" in html and "Test: planted errors (1)" in html


def test_planted_ticket_shows_claims_correction_and_comparison(client):
    html = _page(client, "/?ticket=T001")
    assert "Test: planted error (wrong deadline length)" in html
    found = html.split("What the checker found")[1]
    assert 'lb-contradicted">Wrong</strong>' in found
    assert "SHIP-3 says 3-6 working days" in found
    assert "Corrected to: <em>Deliveries to Italy usually take 3-6" in found
    assert 'lb-unverified">Please double-check</strong>' in found
    assert "This number doesn&#39;t appear in our policies or the order." in found
    assert "Checker's reason: &#39;2&#39; is not in any quote or the order lines" in found
    details = found.split("<summary>Show details</summary>")[1]
    assert '"Other EU countries: 3-6 working days"' in details.split("</details>")[0]
    assert "<summary>Show details: 1 claim OK</summary>" in found
    assert 'lb-supported">OK</strong>: Your order was dispatched' in found
    assert "Compare with first draft (1 changed sentence)" in html
    assert 'changed-old planted">Deliveries to Italy take 1-2 working days [SHIP-3].' in html
    assert 'changed-new">Deliveries to Italy usually take 3-6' in html
    assert "Order LHK-1008" in html
    assert "Second check after correcting: done, nothing left to fix" in html


def test_ticket_without_result_says_not_run(client):
    html = _page(client, "/?ticket=T003")
    assert "Not checked yet: API usage limit reached." in html
    assert "Draft for T003." in html and "What the checker found" not in html
    assert "Not checked yet." in _page(client, "/?ticket=T004")


def test_customer_text_is_escaped(client, monkeypatch):
    ticket = {"id": "T001", "order_id": None, "expected": "injection", "message": "<script>alert(1)</script>"}
    monkeypatch.setattr(app_module, "get_ticket", lambda tid: ticket)
    html = _page(client, "/?ticket=T001")
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_unknown_ticket_is_404(client):
    assert client.get("/?ticket=T999").status_code == 404


def test_decisions_are_stored_with_timestamp(client):
    r = client.post("/tickets/T001/decision", json={"decision": "approved", "reply": "Hello", "source": "saved"})
    assert r.status_code == 200 and r.json["decision"] == "approved" and "T" in r.json["decided_at"]
    client.post("/tickets/T001/decision", json={"decision": "edited", "reply": "Edited text"})
    html = _page(client, "/?ticket=T001")
    assert "Current decision: <strong>edited</strong>" in html
    assert "(2 decisions)" in html
    assert ">Edited text</textarea>" in html
    assert "test: planted error edited</div>" in html


def test_bad_decisions_are_rejected(client):
    assert client.post("/tickets/T001/decision", json={"decision": "send", "reply": "x"}).status_code == 400
    assert client.post("/tickets/T001/decision", json={"decision": "approved", "reply": " "}).status_code == 400
    assert client.post("/tickets/T999/decision", json={"decision": "approved", "reply": "x"}).status_code == 404


@pytest.mark.parametrize("mock", ["true", "false"])
def test_run_live_is_disabled_in_mock_mode_or_without_key(client, monkeypatch, mock):
    monkeypatch.setenv("MOCK_AI", mock)
    monkeypatch.setattr(app_module, "handle_ticket", lambda t: pytest.fail("no API call"))
    html = _page(client)
    assert "disabled>Run live" in html and "Live checking is off (demo mode)." in html
    assert client.post("/tickets/T001/run").status_code == 403


def test_run_live_stores_and_shows_result(client, monkeypatch):
    monkeypatch.setenv("MOCK_AI", "false")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    calls = []
    result = TicketResult("T004", "Live subject", None, "Live draft.", f"Live draft.\n\n{DISCLOSURE}", "verified", [],
                          [_claim("Live draft.", "supported")], None, "skipped: no changes", [], {}, [], 10, 5, 1.0, 0.01)
    monkeypatch.setattr(app_module, "handle_ticket", lambda t: calls.append(t["id"]) or result)
    response = client.post("/tickets/T004/run")
    assert response.status_code == 302 and calls == ["T004"]
    html = _page(client, "/?ticket=T004")
    assert "Live run finished: OK to send" in html
    assert "Live run 20" in html and "Live subject" in html
    assert "Show the saved result (Not checked yet)" in html
    assert "disabled>Run live" not in html
    saved = _page(client, "/?ticket=T004&source=saved")
    assert "Showing the saved result (Not checked yet)" in saved and "Live subject" not in saved


def test_db_latest_per_ticket(tmp_path):
    path = str(tmp_path / "d.db")
    db.add_decision(path, "T001", "approved", "a", None)
    db.add_decision(path, "T001", "escalated", "a", None)
    db.add_decision(path, "T002", "edited", "b", "saved")
    latest = db.latest_decisions(path)
    assert latest["T001"]["decision"] == "escalated" and latest["T002"]["decision"] == "edited"
    with pytest.raises(ValueError):
        db.add_decision(path, "T001", "deleted", "a", None)


def test_compare_marks_changed_sentences_and_keeps_tags_with_their_sentence(tmp_path):
    old, new = compare("A first one. A second one.\n\nBye.", "A first one. A better one.\n\nBye.")
    assert [s["changed"] for s in old[0]] == [False, True] == [s["changed"] for s in new[0]]
    assert not new[1][0]["changed"]
    assert sentences("It ships today [SHIP-2]. Thanks [ORDER].\n\nBye") == [
        ["It ships today [SHIP-2].", "Thanks [ORDER]."], ["Bye"]]
    assert load_saved(tmp_path) == {}


def test_reply_textarea_has_no_citation_tags(client):
    html = _page(client, "/?ticket=T001")
    textarea = html.split('<textarea id="reply"')[1].split("</textarea>")[0]
    assert "[ORDER]" not in textarea and "[SHIP-3]" not in textarea
    assert "dispatched on 2 December 2026. Deliveries to Italy usually take 3-6 working days after dispatch." in textarea
    sources = html.split("<summary>Show sources</summary>")[1].split("</details>")[0]
    assert "2 December 2026 [ORDER]." in sources


@pytest.mark.parametrize("reason, expected", [
    ("no source given", "No policy section supports this."),
    ("please double-check: field 'condition' not copied from the sentence",
     "The checker couldn't match this word for word with the policy."),
    ("The quotes do not state the 3-day limit", "The checker couldn't match this word for word with the policy."),
    ("quote not found in [RET-4]", "The quoted policy text couldn't be found."),
    ("'12.95' is not in any quote or the order lines", "This number doesn't appear in our policies or the order."),
    ("SHIP-3 says 3-6 working days.", "SHIP-3 says 3-6 working days."),
])
def test_friendly_reason(reason, expected):
    assert friendly_reason(reason) == expected


def test_strip_citations_and_friendly_problem():
    assert strip_citations("Refund to iDEAL [ORDER][PAY-6]. Free [ret-5], see:\n- item [SHIP-3]") == (
        "Refund to iDEAL. Free, see:\n- item")
    original = "Still unsupported after rewriting: 'toaster in order' (no source given)"
    assert friendly_problem(original) == {
        "text": "Still not supported after correcting: No policy section supports this ('toaster in order').",
        "original": original}
    wrong = friendly_problem("Still contradicted after rewriting: 'refund days' (RET-6 says 14 days.)")
    assert wrong["text"] == "Still wrong after correcting: RET-6 says 14 days ('refund days')."
    other = "Second check failed: timeout"
    assert friendly_problem(other) == {"text": other, "original": other}


def test_problem_lines_are_friendly_with_original_in_tooltip(tmp_path, results_dir):
    path = results_dir / "final_clean.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["results"][0]["verified"]["status"] = "needs_agent"
    data["results"][0]["verified"]["problems"] = ["Still unsupported after rewriting: 'toaster in order' (no source given)"]
    path.write_text(json.dumps(data), encoding="utf-8")
    client = create_app({"TESTING": True, "DATABASE": str(tmp_path / "p.db"), "RESULTS_DIR": str(results_dir)}).test_client()
    html = _page(client, "/?ticket=T002")
    assert ('title="Still unsupported after rewriting: &#39;toaster in order&#39; (no source given)">'
            "Still not supported after correcting: No policy section supports this (&#39;toaster in order&#39;).</p>") in html
