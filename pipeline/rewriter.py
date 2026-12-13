"""Rewriter: turns the verifier's verdicts into a safe reply, without another model call."""
from dataclasses import dataclass, field

from pipeline.verifier import HANDOVER, UNVERIFIED, Claim, find_span

DEFAULT_TOPIC = "one point in your question"
KEEP_LABELS = ("supported", UNVERIFIED)


@dataclass
class Rewrite:
    """The rewritten body and what was changed."""

    body: str
    status: str
    changes: list[dict] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return items[0] if items else DEFAULT_TOPIC
    return ", ".join(items[:-1]) + " or " + items[-1]


def handover_sentence(claims: list[Claim]) -> str:
    topics = []
    for claim in claims:
        topic = (claim.handover_topic or claim.claim or DEFAULT_TOPIC).strip().rstrip(".")
        if topic not in topics:
            topics.append(topic)
    return HANDOVER.format(topic=_join(topics))


def _replacement(claims: list[Claim]) -> tuple[str, str]:
    if len(claims) == 1 and claims[0].label == "contradicted" and claims[0].corrected_sentence:
        return "corrected", claims[0].corrected_sentence.strip()
    return "handover", handover_sentence(claims)


def rewrite(body: str, claims: list[Claim]) -> Rewrite:
    """Apply the verdicts to `body`. Supported text is never touched."""
    flagged = [c for c in claims if c.label not in KEEP_LABELS]
    if not flagged:
        return Rewrite(body, "verified")

    problems, located = [], []
    for claim in flagged:
        span = find_span(body, claim.sentence)
        if span is None:
            problems.append(f"Could not find the sentence for the {claim.label} claim "
                            f"'{claim.claim}' in the reply; edit it by hand.")
        else:
            located.append((span, claim))

    groups: list[list] = []
    for (start, end), claim in sorted(located, key=lambda item: item[0]):
        if groups and start < groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], end)
            groups[-1][2].append(claim)
        else:
            groups.append([start, end, [claim]])

    changes, new_body = [], body
    for start, end, group in reversed(groups):
        old = body[start:end]
        action, new = _replacement(group)
        if old.startswith("- ") and not new.startswith("- "):
            new = "- " + new
        new_body = new_body[:start] + new + new_body[end:]
        changes.append({"action": action, "old": old, "new": new,
                        "claims": [c.claim for c in group], "labels": [c.label for c in group]})
    changes.reverse()

    return Rewrite(new_body, "needs_agent" if problems else "rewritten", changes, problems)


def add_disclosure(body: str, disclosure: str) -> str:
    body = body.rstrip()
    if disclosure in body:
        return body
    return f"{body}\n\n{disclosure}"
