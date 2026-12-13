import pytest

from pipeline.rewriter import HANDOVER, add_disclosure, rewrite
from pipeline.verifier import Claim

BODY = ("Hi Elif,\n\nYour order was delivered on 18 November 2026 [ORDER].\n"
        "- You then send the item back within 14 days of us telling you [RET-4].\n"
        "We will ask PostNL to redirect the parcel, which adds 1 working day [SHIP-6].\n\n"
        "Kind regards")
DELIVERED = "Your order was delivered on 18 November 2026 [ORDER]."
RET4 = "You then send the item back within 14 days of us telling you [RET-4]."
REDIRECT = "We will ask PostNL to redirect the parcel, which adds 1 working day [SHIP-6]."


def make(sentence, label="supported", corrected=None, topic=None, name="claim") -> Claim:
    return Claim(sentence, name, "policy_rule", ["X-1"], [], [], label, "r",
                 corrected_sentence=corrected, handover_topic=topic)


@pytest.mark.parametrize("label", ["supported", "unverified"])
def test_supported_and_unverified_text_is_never_changed(label):
    result = rewrite(BODY, [make(DELIVERED), make(RET4, label)])
    assert result.status == "verified" and result.body == BODY and result.changes == []


def test_contradicted_claim_is_corrected_and_keeps_the_bullet():
    fixed = "You then send the item back within 14 days of telling us [RET-4]."
    result = rewrite(BODY, [make(DELIVERED), make(RET4, "contradicted", corrected=fixed)])
    assert result.status == "rewritten" and result.changes[0]["action"] == "corrected"
    assert result.body == BODY.replace(RET4, fixed)
    assert "\n- Fixed [RET-4].\n" in rewrite(BODY, [make("- " + RET4, "contradicted", corrected="Fixed [RET-4].")]).body


@pytest.mark.parametrize("label", ["unsupported", "contradicted"])
def test_flag_without_correction_becomes_handover(label):
    result = rewrite(BODY, [make(REDIRECT, label, topic="whether we can redirect your parcel")])
    assert HANDOVER.format(topic="whether we can redirect your parcel") in result.body
    assert REDIRECT not in result.body and result.changes[0]["action"] == "handover"


def test_two_flags_in_one_sentence_give_one_handover():
    result = rewrite(BODY, [make(REDIRECT, "unsupported", topic="whether we can redirect your parcel"),
                            make(REDIRECT, "contradicted", corrected="Ignored.", topic="the extra delivery time")])
    assert len(result.changes) == 1 and "Ignored." not in result.body
    assert "I can't confirm whether we can redirect your parcel or the extra delivery time right now" in result.body


def test_overlapping_clause_and_sentence_are_merged():
    clause = "which adds 1 working day [SHIP-6]."
    result = rewrite(BODY, [make(REDIRECT, "unsupported", topic="a"), make(clause, "unsupported", topic="b")])
    assert len(result.changes) == 1 and "PostNL" not in result.body and "working day" not in result.body


def test_missing_handover_topic_uses_claim_topic():
    result = rewrite(BODY, [make(REDIRECT, "unsupported", name="the parcel redirect")])
    assert "I can't confirm the parcel redirect right now" in result.body


def test_sentence_not_found_needs_agent():
    result = rewrite(BODY, [make("We give everyone a free mixer.", "unsupported", topic="x")])
    assert result.status == "needs_agent" and "edit it by hand" in result.problems[0] and result.body == BODY


def test_disclosure_added_once():
    once = add_disclosure("Hi\n\nKind regards\n", "Written with AI help.")
    assert once == "Hi\n\nKind regards\n\nWritten with AI help."
    assert add_disclosure(once, "Written with AI help.") == once
