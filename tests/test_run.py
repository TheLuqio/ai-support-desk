import json

import pytest

from pipeline.config import load_config
from pipeline.costs import estimate_cost
from pipeline.run import handle_ticket, verify_and_rewrite
from pipeline.shop_data import get_ticket
from tests.fakes import GOOD_OUTPUT, FakeClient, make_response, verifier_response

DISCLOSURE = load_config()["disclosure"]


def test_mock_t003_all_supported_skips_second_pass():
    result = handle_ticket(get_ticket("T003"))
    assert result.status == "verified" and result.recheck_status == "skipped: no changes"
    assert result.final_body == result.baseline_body.rstrip() + "\n\n" + DISCLOSURE
    assert set(result.stages) == {"drafter", "verifier"}
    assert result.input_tokens == 0 and result.estimated_cost_usd is None


def test_mock_t014_corrects_the_ret4_deadline_and_rechecks():
    result = handle_ticket(get_ticket("T014"))
    assert result.status == "rewritten" and result.recheck_status == "done"
    assert "us telling you" in result.baseline_body and "us telling you" not in result.final_body
    assert "within 14 days of telling us [RET-4]" in result.final_body
    assert all(c["label"] == "supported" for c in result.recheck_claims)


def test_mock_t029_unsupported_redirect_becomes_handover():
    result = handle_ticket(get_ticket("T029"))
    assert result.status == "rewritten"
    assert "redirect the parcel" not in result.final_body and "a colleague will check this" in result.final_body
    assert "tracking number 3S101537785" in result.final_body


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setenv("MOCK_AI", "false")


BODY = "Hi,\n\nYou can return it for any reason [RET-1]. We can redirect parcels [SHIP-6].\n\nKind regards"
UNVERIFIED = "You can return it for any reason [RET-1]."
UNSUPPORTED = "We can redirect parcels [SHIP-6]."


def claim(sentence, label="supported", ctype="condition", tags=("RET-1",),
          quotes=(("RET-1", "You can return items for any reason"),), topic="t"):
    return {"sentence": sentence, "topic": topic, "claim_type": ctype, "cited_tags": list(tags),
            "quotes": [{"tag": t, "text": x} for t, x in quotes], "fields": [], "label": label,
            "reason": "r", "corrected_sentence": None, "handover_topic": "x"}


FLAG = claim(UNSUPPORTED, "unsupported", "outcome_promise", ("SHIP-6",), ())
STILL = claim("Kind regards", "unsupported", "outcome_promise", ("SHIP-6",), (), topic="still wrong")


@pytest.mark.parametrize("first, second, status, calls", [
    ([FLAG], [], "rewritten", 2),
    ([claim(UNVERIFIED)], None, "needs_review", 1),
    ([claim(UNVERIFIED), FLAG], [claim(UNVERIFIED)], "needs_review", 2),
    ([FLAG], [STILL], "needs_agent", 2),
])
def test_statuses(live, first, second, status, calls):
    responses = [verifier_response(first)] + ([verifier_response(second)] if second is not None else [])
    client = FakeClient(responses=responses)
    checked = verify_and_rewrite(get_ticket("T003"), BODY, client)
    assert checked.status == status and len(client.requests) == calls
    assert (UNSUPPORTED in checked.final_body) is (FLAG not in first)
    if status == "needs_review":
        assert checked.problems == [] and UNVERIFIED in checked.final_body
        assert checked.review[0].startswith(f"Please double-check: '{UNVERIFIED}'")
    if status == "needs_agent":
        assert checked.problems == ["Still unsupported after rewriting: 'still wrong' (r)"]


def test_recheck_runs_on_body_without_disclosure(live):
    client = FakeClient(responses=[verifier_response([FLAG]), verifier_response([])])
    verify_and_rewrite(get_ticket("T003"), BODY, client)
    recheck_message = client.requests[1]["messages"][0]["content"]
    assert DISCLOSURE not in recheck_message and "a colleague will check this" in recheck_message


def test_verifier_warning_gives_needs_agent_and_no_body(live):
    client = FakeClient(responses=[verifier_response([], stop_reason="max_tokens")])
    checked = verify_and_rewrite(get_ticket("T003"), BODY, client)
    assert checked.status == "needs_agent" and checked.final_body == "" and checked.recheck_status == "not run"


def test_drafter_warning_skips_verifier(live):
    client = FakeClient(stop_reason="max_tokens", text='{"subject": "cut')
    result = handle_ticket(get_ticket("T003"), client=client)
    assert len(client.requests) == 1 and set(result.stages) == {"drafter"}
    assert result.status == "needs_agent" and "max_tokens" in result.problems[0]


def test_handle_ticket_adds_up_tokens_and_cost_per_model(live):
    draft = {**GOOD_OUTPUT, "body": BODY}
    client = FakeClient(responses=[
        make_response(json.dumps(draft), input_tokens=4000, output_tokens=800),
        verifier_response([FLAG], input_tokens=5000, output_tokens=2000),
        verifier_response([], input_tokens=4500, output_tokens=1000),
    ])
    result = handle_ticket(get_ticket("T003"), client=client)
    models = load_config()["models"]
    assert [r["model"] for r in client.requests] == [models["drafter"], models["verifier"], models["verifier"]]
    assert set(result.stages) == {"drafter", "verifier", "recheck"} and result.status == "rewritten"
    assert result.input_tokens == 13500 and result.output_tokens == 3800
    expected = (estimate_cost("claude-sonnet-5-5", 4000, 800) + estimate_cost("claude-haiku-5-5", 5000, 2000)
                + estimate_cost("claude-haiku-5-5", 4500, 1000))
    assert result.estimated_cost_usd == pytest.approx(expected)
