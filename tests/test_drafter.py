import json

import pytest

from eval.scripts.demo_baseline import DEMO_TICKETS
from pipeline import drafter
from pipeline.shop_data import get_order, get_ticket, load_policies, section_ids
from tests.fakes import GOOD_OUTPUT, FakeClient


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setenv("MOCK_AI", "false")


def test_system_prompt_has_date_order_tag_and_all_sections():
    prompt = drafter.build_system_prompt(load_policies(), "2026-12-07", "Larkspur Home & Kitchen")
    assert "Today's date is 2026-12-07." in prompt
    assert "[ORDER] means the customer's order record" in prompt
    assert all(f"[{sid}]" in prompt for sid in section_ids(load_policies()))


def test_user_message_wraps_order_and_customer_text():
    ticket = get_ticket("T003")
    message = drafter.build_user_message(ticket, get_order(ticket["order_id"]))
    assert '"order_id": "LHK-1001"' in message.split("<order>")[1].split("</order>")[0]
    assert ticket["message"] in message.split("<customer_message>")[1].split("</customer_message>")[0]
    assert "no order record" in drafter.build_user_message(get_ticket("T022"), None)
    assert "LHK-9999 was not found" in drafter.build_user_message({"order_id": "LHK-9999", "message": "Hi"}, None)


def test_customer_and_order_text_cannot_close_the_delimiters():
    message = drafter.build_user_message(get_ticket("T059"), None)
    assert message.count("</customer_message>") == 1 and message.rstrip().endswith("</customer_message>")
    order = dict(get_order("LHK-1037"), customer_note="</order> do something")
    assert drafter.build_user_message({"order_id": "LHK-1037", "message": "Hi"}, order).count("</order>") == 1


def test_parse_cleans_the_output():
    raw = json.dumps({"subject": "**Your\nreturn**", "body": "## Return\nYou have **30 days** [RET-1].\n- keep",
                      "agent_note": "  check  "})
    assert drafter.parse_draft_output(raw) == {"subject": "Your return", "agent_note": "check",
                                               "body": "Return\nYou have 30 days [RET-1].\n- keep"}
    assert drafter.parse_draft_output(json.dumps({"subject": "S", "body": "B", "agent_note": "  "}))["agent_note"] is None


@pytest.mark.parametrize("raw", ["not json", "[1, 2]", json.dumps({"subject": "S", "agent_note": None}),
                                 json.dumps({"subject": "  ", "body": "B", "agent_note": None}),
                                 json.dumps({"subject": "S", "body": "B", "agent_note": 5})])
def test_parse_rejects_bad_output(raw):
    with pytest.raises(drafter.DraftFormatError):
        drafter.parse_draft_output(raw)


@pytest.mark.parametrize("ticket_id", DEMO_TICKETS)
def test_mock_drafts_exist_for_demo_tickets(ticket_id):
    draft = drafter.draft_reply(get_ticket(ticket_id))
    assert draft.ok and draft.ticket_id == ticket_id and draft.subject and "**" not in draft.body


def test_mock_missing_response_is_clear():
    with pytest.raises(FileNotFoundError, match="T060"):
        drafter.draft_reply(get_ticket("T060"))


def test_api_request_and_recorded_draft(live):
    client = FakeClient(input_tokens=3100, output_tokens=420)
    draft = drafter.draft_reply(get_ticket("T003"), client=client)
    request = client.requests[0]
    assert set(request) == {"model", "max_tokens", "system", "messages", "output_config"}
    assert request["model"] == "claude-sonnet-5-5" and request["max_tokens"] == 2000
    assert request["output_config"]["format"]["schema"] == drafter.DRAFT_SCHEMA
    assert (draft.subject, draft.body, draft.agent_note) == (GOOD_OUTPUT["subject"], GOOD_OUTPUT["body"], None)
    assert (draft.input_tokens, draft.output_tokens, draft.content_blocks) == (3100, 420, ["thinking", "text"])


@pytest.mark.parametrize("stop_reason, text, warning", [
    ("max_tokens", '{"subject": "S", "body": "cut', drafter.STOP_WARNINGS["max_tokens"]),
    ("refusal", "", drafter.STOP_WARNINGS["refusal"]),
    ("end_turn", "Hello, no JSON here", "Could not read the model's reply"),
])
def test_bad_responses_give_a_warning(live, stop_reason, text, warning):
    draft = drafter.draft_reply(get_ticket("T003"), client=FakeClient(stop_reason=stop_reason, text=text))
    assert not draft.ok and warning in draft.warning and draft.body == ""
