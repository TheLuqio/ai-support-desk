"""Full pipeline for one ticket: drafter -> verifier -> rewriter -> second verifier pass."""
from dataclasses import asdict, dataclass, field

import anthropic

from pipeline.config import load_config
from pipeline.costs import estimate_cost
from pipeline.drafter import draft_reply
from pipeline.rewriter import add_disclosure, rewrite
from pipeline.verifier import UNVERIFIED, verify


def stage(model: str, input_tokens: int, output_tokens: int, latency_s: float) -> dict:
    return {"model": model, "input_tokens": input_tokens, "output_tokens": output_tokens,
            "latency_s": latency_s, "estimated_cost_usd": estimate_cost(model, input_tokens, output_tokens)}


def _stage_of(result) -> dict:
    return stage(result.model, result.input_tokens, result.output_tokens, result.latency_s)


@dataclass
class VerifiedReply:
    """Outcome of verify -> rewrite -> recheck for one reply body."""

    final_body: str
    status: str
    problems: list[str]
    claims: list[dict]
    recheck_claims: list[dict] | None
    recheck_status: str
    changes: list[dict]
    stages: dict[str, dict] = field(default_factory=dict)
    skipped: list[dict] = field(default_factory=list)
    unchecked_number_sentences: list[str] = field(default_factory=list)
    review: list[str] = field(default_factory=list)


def verify_and_rewrite(ticket: dict, body: str, client: anthropic.Anthropic | None = None) -> VerifiedReply:
    """Verify `body`, rewrite flagged claims, re-verify the result and add the disclosure."""
    first = verify(ticket, body, client)
    stages = {"verifier": _stage_of(first)}
    if not first.ok:
        return VerifiedReply("", "needs_agent", [first.warning], [], None, "not run", [], stages)

    fixed = rewrite(body, first.claims)
    problems = list(fixed.problems)
    recheck_claims, recheck_status = None, "skipped: no changes"
    last_claims = first.claims
    if fixed.status != "verified":
        second = verify(ticket, fixed.body, client, recheck=True)
        stages["recheck"] = _stage_of(second)
        if not second.ok:
            recheck_status = "failed"
            problems.append(f"Second check failed: {second.warning}")
        else:
            recheck_status = "done"
            recheck_claims = [asdict(c) for c in second.claims]
            problems += [f"Still {c.label} after rewriting: '{c.claim}' ({c.reason})"
                         for c in second.claims if c.label not in ("supported", UNVERIFIED)]
            last_claims = second.claims

    review = [f"Please double-check: '{c.sentence}' ({c.reason})"
              for c in last_claims if c.label == UNVERIFIED]
    if problems:
        status = "needs_agent"
    elif review:
        status = "needs_review"
    else:
        status = fixed.status
    return VerifiedReply(
        final_body=add_disclosure(fixed.body, load_config()["disclosure"]),
        status=status,
        problems=problems,
        claims=[asdict(c) for c in first.claims],
        recheck_claims=recheck_claims,
        recheck_status=recheck_status,
        changes=fixed.changes,
        stages=stages,
        skipped=first.skipped,
        unchecked_number_sentences=first.unchecked_number_sentences,
        review=review,
    )


@dataclass
class TicketResult:
    """Everything the review page and the evaluation need for one ticket."""

    ticket_id: str
    subject: str
    agent_note: str | None
    baseline_body: str
    final_body: str
    status: str
    problems: list[str]
    claims: list[dict]
    recheck_claims: list[dict] | None
    recheck_status: str
    changes: list[dict]
    stages: dict[str, dict]
    review: list[str]
    input_tokens: int
    output_tokens: int
    latency_s: float
    estimated_cost_usd: float | None


def summarise_stages(stages: dict[str, dict]) -> tuple[int, int, float, float | None]:
    """Total input tokens, output tokens, latency and cost (None if any price is unknown)."""
    costs = [s["estimated_cost_usd"] for s in stages.values()]
    return (
        sum(s["input_tokens"] for s in stages.values()),
        sum(s["output_tokens"] for s in stages.values()),
        round(sum(s["latency_s"] for s in stages.values()), 2),
        None if any(c is None for c in costs) else round(sum(costs), 6),
    )


def handle_ticket(ticket: dict, client: anthropic.Anthropic | None = None) -> TicketResult:
    """Draft, verify, rewrite and re-verify the reply to one ticket."""
    draft = draft_reply(ticket, client)
    stages = {"drafter": _stage_of(draft)}

    if draft.ok:
        checked = verify_and_rewrite(ticket, draft.body, client)
        stages.update(checked.stages)
    else:
        checked = VerifiedReply("", "needs_agent", [draft.warning], [], None, "not run", [])

    input_tokens, output_tokens, latency, cost = summarise_stages(stages)
    return TicketResult(
        ticket_id=ticket["id"],
        subject=draft.subject,
        agent_note=draft.agent_note,
        baseline_body=draft.body,
        final_body=checked.final_body,
        status=checked.status,
        problems=checked.problems,
        claims=checked.claims,
        recheck_claims=checked.recheck_claims,
        recheck_status=checked.recheck_status,
        changes=checked.changes,
        stages=stages,
        review=checked.review,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_s=latency,
        estimated_cost_usd=cost,
    )
