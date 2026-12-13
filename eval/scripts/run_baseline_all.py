"""Run the baseline drafter (no verifier) on all test tickets with the live API."""
import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone

import anthropic

from pipeline.config import is_mock, load_config, project_path
from pipeline.costs import estimate_cost
from pipeline.drafter import draft_reply
from pipeline.shop_data import load_tickets


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_json(path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _totals(results: list[dict], model: str) -> dict:
    drafts = [r["draft"] for r in results if r["draft"]]
    input_tokens = sum(d["input_tokens"] for d in drafts)
    output_tokens = sum(d["output_tokens"] for d in drafts)
    cost = estimate_cost(model, input_tokens, output_tokens)
    return {
        "tickets": len(results),
        "drafts_ok": sum(1 for d in drafts if d["warning"] is None),
        "drafts_with_warning": sum(1 for d in drafts if d["warning"] is not None),
        "errors": sum(1 for r in results if r["error"]),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_latency_s": round(sum(d["latency_s"] for d in drafts), 2),
        "estimated_cost_usd": round(cost, 4) if cost is not None else None,
    }


def run(name: str, limit: int | None = None, overwrite: bool = False,
        client: anthropic.Anthropic | None = None) -> dict:
    """Draft every ticket, saving the results file after each one; returns the run data."""
    config = load_config()
    model = config["models"]["drafter"]
    out_path = project_path("results") / f"{name}.json"
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} already exists; use --overwrite or another --name.")

    tickets = load_tickets()[:limit] if limit else load_tickets()
    client = client or anthropic.Anthropic()
    run_data = {
        "_label": "Baseline run (drafter only, no verifier) on the fictional test tickets.",
        "run": {
            "name": name,
            "started_at": now(),
            "finished_at": None,
            "model": model,
            "max_tokens": config["drafter"]["max_tokens"],
            "shop_today": config["shop"]["today"],
            "pricing_usd_per_mtok": config.get("pricing", {}).get(model),
        },
        "totals": {},
        "results": [],
    }

    for i, ticket in enumerate(tickets, start=1):
        result = {"ticket": ticket, "draft": None, "error": None}
        try:
            draft = draft_reply(ticket, client=client)
            result["draft"] = asdict(draft)
            status = "ok" if draft.ok else f"WARNING ({draft.stop_reason})"
            print(f"[{i:2}/{len(tickets)}] {ticket['id']} {status:<22} "
                  f"in/out {draft.input_tokens}/{draft.output_tokens}  {draft.latency_s:.1f}s")
        except anthropic.AuthenticationError:
            raise
        except anthropic.APIError as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[{i:2}/{len(tickets)}] {ticket['id']} ERROR {result['error']}")
        run_data["results"].append(result)
        run_data["totals"] = _totals(run_data["results"], model)
        save_json(out_path, run_data)

    run_data["run"]["finished_at"] = now()
    save_json(out_path, run_data)
    return run_data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="results file name (without .json)")
    parser.add_argument("--limit", type=int, help="only run the first N tickets")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing results file")
    args = parser.parse_args()

    if is_mock():
        print("MOCK_AI is on, but this script needs the live API (mock responses exist only for "
              "the demo tickets). Set MOCK_AI=false in .env.")
        return 1

    try:
        data = run(args.name, args.limit, args.overwrite)
    except FileExistsError as exc:
        print(exc)
        return 1
    except anthropic.AuthenticationError as exc:
        print(f"Authentication failed - check ANTHROPIC_API_KEY in .env ({exc}).")
        return 1

    t = data["totals"]
    cost = f"${t['estimated_cost_usd']:.4f}" if t["estimated_cost_usd"] is not None else "unknown (no price in config.yaml)"
    print("\n" + "=" * 60)
    print(f"Tickets: {t['tickets']}  ok: {t['drafts_ok']}  warnings: {t['drafts_with_warning']}  errors: {t['errors']}")
    print(f"Input tokens:  {t['input_tokens']:,}")
    print(f"Output tokens: {t['output_tokens']:,}")
    print(f"Total tokens:  {t['input_tokens'] + t['output_tokens']:,}")
    print(f"Estimated cost: {cost}  (list prices from config.yaml)")
    print(f"Saved to {project_path('results') / (args.name + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
