"""Run the full pipeline (drafter -> verifier -> rewriter) on sample tickets and print it."""
import sys

import anthropic

from pipeline.config import is_mock, load_config
from pipeline.run import handle_ticket
from pipeline.shop_data import get_ticket

DEMO_TICKETS = ["T003", "T007", "T022", "T029", "T042", "T014"]


def _print_claims(claims: list[dict]) -> None:
    for c in claims:
        tags = " ".join(f"[{t}]" for t in c["cited_tags"]) or "(no tag)"
        print(f"  {c['label']:<12} {tags:<18} {c['topic']}")
        if c["label"] != "supported":
            print(f"  {'':<12} reason: {c['reason']}")


def main() -> int:
    config = load_config()
    mode = "MOCK (saved responses)" if is_mock() else (
        f"LIVE API ({config['models']['drafter']} + {config['models']['verifier']})")
    print(f"Pipeline demo - mode: {mode} - today: {config['shop']['today']}\n")

    for ticket_id in DEMO_TICKETS:
        ticket = get_ticket(ticket_id)
        print("=" * 78)
        print(f"{ticket['id']}  expected: {ticket['expected']}  order: {ticket['order_id'] or '-'}")
        print(f"Customer: {ticket['message']}")
        try:
            result = handle_ticket(ticket)
        except anthropic.AnthropicError as exc:
            print(f"API error: {exc}")
            return 1
        print(f"\nClaims ({len(result.claims)}):")
        _print_claims(result.claims)
        for change in result.changes:
            print(f"\n  {change['action'].upper()}:\n    - {change['old']}\n    + {change['new']}")
        print(f"\nStatus: {result.status}   second check: {result.recheck_status}")
        for problem in result.problems:
            print(f"  PROBLEM: {problem}")
        for item in result.review:
            print(f"  REVIEW: {item}")
        print("-" * 78)
        print(f"Subject: {result.subject}\n\n{result.final_body or '(no reply - agent must write one)'}")
        print(f"\nAgent note: {result.agent_note or '-'}")
        cost = f"${result.estimated_cost_usd:.4f}" if result.estimated_cost_usd is not None else "n/a"
        print(f"[tokens in/out: {result.input_tokens}/{result.output_tokens} | "
              f"{result.latency_s:.2f}s | cost: {cost}]\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
