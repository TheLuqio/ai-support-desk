"""Final evaluation of the frozen verifier (v3) on drafts it was not developed on."""
import argparse
import csv
import json
import random
import statistics
import sys
from collections import Counter
from dataclasses import asdict

import anthropic

from eval.scripts.run_baseline_all import now, run as run_drafter, save_json
from pipeline.config import is_mock, load_config, project_path
from pipeline.run import stage, summarise_stages, verify_and_rewrite
from pipeline.shop_data import get_ticket
from pipeline.verifier import SENTENCE_SPLIT, TAG, UNVERIFIED, extract_facts, loose, sources_for

SEED = 2026
N_PLANTED = 30
RUN2 = "baseline_run2"
TYPES = ["wrong_amount", "wrong_deadline_length", "wrong_start_event",
         "wrong_payment_method", "wrong_condition", "extra_promise"]
NUMBER_TYPES = ("wrong_amount", "wrong_deadline_length")
PLANTED_LABEL = ("Synthetic test data: one error planted per reply in baseline_run2, created "
                 "separately from the verifier and reviewed by hand (fictional tickets).")
SETS = ("planted", "clean")
FLAGGED = ("contradicted", "unsupported")
CSV_COLUMNS = ["ticket", "pass", "label", "sentence", "reason", "my_judgement"]


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def planted_path():
    return project_path("planted_errors")


def results_path(name: str):
    return project_path("results") / name


def cited_sentences(body: str) -> list[str]:
    return [s.strip() for s in SENTENCE_SPLIT.split(body) if TAG.search(s)]


def _usable(entry: dict) -> bool:
    draft = entry.get("draft")
    return bool(draft and not draft.get("warning") and draft.get("body"))


def pick(run2: dict, seed: int = SEED, n: int = N_PLANTED) -> dict:
    """Skeleton for the planted errors: n random cited replies get a suggested type each."""
    entries = [e for e in run2["results"] if _usable(e) and cited_sentences(e["draft"]["body"])]
    chosen = random.Random(seed).sample(entries, n)
    chosen_ids = {e["ticket"]["id"] for e in chosen}
    return {
        "_label": PLANTED_LABEL,
        "seed": seed,
        "source": RUN2,
        "planted": [{"ticket": e["ticket"]["id"], "type": TYPES[i % len(TYPES)],
                     "original_sentence": "", "changed_sentence": "",
                     "cited_sentences": cited_sentences(e["draft"]["body"])}
                    for i, e in enumerate(chosen)],
        "clean": [e["ticket"]["id"] for e in run2["results"] if e["ticket"]["id"] not in chosen_ids],
    }


def _tags(text: str) -> list[str]:
    return sorted(t.upper() for t in TAG.findall(text))


def _source_numbers(ticket: dict) -> set[float]:
    sources, _ = sources_for(ticket)
    numbers = set()
    for text in sources.values():
        numbers |= extract_facts(text)[1]
    return numbers


def check_planted(planted: dict, run2: dict, n: int = N_PLANTED) -> tuple[list[str], list[str]]:
    """(errors, warnings) for the planted-errors file against the run2 bodies."""
    bodies = {e["ticket"]["id"]: e["draft"]["body"] for e in run2["results"] if _usable(e)}
    errors, warnings = [], []
    items = planted.get("planted", [])
    if len(items) != n:
        errors.append(f"{len(items)} planted errors, expected {n}")
    counts = Counter(p.get("type") for p in items)
    if any(t not in TYPES for t in counts) or len(set(counts.values())) > 1 or len(counts) != len(TYPES):
        errors.append(f"types not spread evenly over {TYPES}: {dict(counts)}")
    if len({p["ticket"] for p in items}) != len(items):
        errors.append("a ticket has more than one planted error")
    if set(planted.get("clean", [])) & {p["ticket"] for p in items}:
        errors.append("a ticket is both planted and clean")

    for p in items:
        tid, old, new = p["ticket"], p.get("original_sentence", ""), p.get("changed_sentence", "")
        body = bodies.get(tid)
        if body is None:
            errors.append(f"{tid}: no usable run2 reply")
            continue
        if not old or body.count(old) != 1:
            errors.append(f"{tid}: original sentence occurs {body.count(old) if old else 0} times in the reply")
        if not new or new.strip() == old.strip():
            errors.append(f"{tid}: changed sentence is empty or unchanged")
            continue
        if not TAG.search(old):
            errors.append(f"{tid}: original sentence has no citation")
        if _tags(new) != _tags(old):
            errors.append(f"{tid}: citation tags changed ({_tags(old)} -> {_tags(new)})")
        if len([s for s in SENTENCE_SPLIT.split(new.strip()) if s.strip()]) != 1:
            errors.append(f"{tid}: changed text is more than one sentence")
        if p.get("type") in NUMBER_TYPES:
            added = extract_facts(new)[1] - extract_facts(old)[1]
            unknown = sorted(added - _source_numbers(get_ticket(tid)))
            if unknown:
                warnings.append(f"{tid}: new number(s) {unknown} do not appear in the policies or order")
    return errors, warnings


def planted_body(body: str, plant: dict) -> str:
    return body.replace(plant["original_sentence"], plant["changed_sentence"], 1)


def totals(results: list[dict]) -> dict:
    """Statuses, labels, tokens and cost over the verified results."""
    stages = [r["verified"]["stages"] for r in results if r["verified"]]
    merged = {f"{i}:{name}": s for i, st in enumerate(stages) for name, s in st.items()}
    input_tokens, output_tokens, latency, cost = summarise_stages(merged)
    labels = Counter(c["label"] for r in results if r["verified"] for c in r["verified"]["claims"])
    return {
        "tickets": len(results),
        "errors": sum(1 for r in results if r["error"]),
        "status": dict(Counter(r["verified"]["status"] for r in results if r["verified"])),
        "first_pass_labels": dict(labels),
        "unverified": labels.get(UNVERIFIED, 0),
        "rechecks_run": sum(1 for st in stages if "recheck" in st),
        "unchecked_number_sentences": sum(len(r["verified"].get("unchecked_number_sentences", []))
                                          for r in results if r["verified"]),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_latency_s": latency,
        "estimated_cost_usd": cost,
    }


def _verify_one(entry: dict, plant: dict | None, client, label: str) -> dict:
    """Verify one run2 reply (with its planted error, if any); API errors are recorded."""
    tid = entry["ticket"]["id"]
    result = {"ticket_id": tid, "expected": entry["ticket"]["expected"], "plant": plant,
              "body": None, "drafter": None, "verified": None, "error": None}
    if not _usable(entry):
        result["error"] = "no usable run2 draft"
        return result
    draft = entry["draft"]
    body = planted_body(draft["body"], plant) if plant else draft["body"]
    result["body"] = body
    result["drafter"] = stage(draft["model"], draft["input_tokens"], draft["output_tokens"], draft["latency_s"])
    try:
        checked = verify_and_rewrite(entry["ticket"], body, client)
        result["verified"] = asdict(checked)
        print(f"{label} {tid} {checked.status}")
    except anthropic.AuthenticationError:
        raise
    except anthropic.APIError as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(f"{label} {tid} ERROR {result['error']}")
    return result


def verify_sets(run2: dict, planted: dict, client=None, limit: int | None = None,
                overwrite: bool = False, retry_errors: bool = False) -> dict[str, dict]:
    """Run the pipeline on the planted and clean replies; saves after every ticket."""
    config = load_config()
    entries = {e["ticket"]["id"]: e for e in run2["results"]}
    plants = {p["ticket"]: p for p in planted["planted"]}
    jobs = {"planted": [p["ticket"] for p in planted["planted"]], "clean": list(planted["clean"])}
    paths = {name: results_path(f"final_{name}.json") for name in SETS}
    for path in paths.values():
        if retry_errors and not path.exists():
            raise FileNotFoundError(f"{path} is missing; run 'verify' first.")
        if path.exists() and not overwrite and not retry_errors:
            raise FileExistsError(f"{path} already exists; use --overwrite or --retry-errors.")

    client = client or anthropic.Anthropic()
    out = {}
    for name in SETS:
        if retry_errors:
            data = _read(paths[name])
            todo = [i for i, r in enumerate(data["results"]) if r["error"]]
            data["run"].setdefault("retries", []).append({"at": now(), "tickets": len(todo)})
        else:
            data = {"_label": f"Final evaluation, {name} replies (fictional tickets"
                              + (", synthetic planted errors)." if name == "planted" else ")."),
                    "run": {"set": name, "baseline": RUN2, "started_at": now(), "finished_at": None,
                            "verifier_version": 3, "verifier_model": config["models"]["verifier"],
                            "max_tokens": config["verifier"]["max_tokens"],
                            "shop_today": config["shop"]["today"]},
                    "totals": {}, "results": []}
            ids = jobs[name][:limit] if limit else jobs[name]
            data["results"] = [None] * len(ids)
            todo = list(range(len(ids)))
        for n, i in enumerate(todo, start=1):
            tid = data["results"][i]["ticket_id"] if retry_errors else jobs[name][i]
            data["results"][i] = _verify_one(entries[tid], plants.get(tid) if name == "planted" else None,
                                             client, f"[{name} {n:2}/{len(todo)}]")
            done = [r for r in data["results"] if r is not None]
            data["totals"] = totals(done)
            save_json(paths[name], {**data, "results": done})
        data["run"]["finished_at"] = now()
        data["totals"] = totals(data["results"])
        save_json(paths[name], data)
        out[name] = data
    return out


def _words(text: str) -> list[str]:
    return loose(TAG.sub(" ", text)).split()


def covers(claim_sentence: str, changed: str) -> bool:
    """True if a claim's sentence is (mostly) the changed sentence."""
    a, b = " ".join(_words(claim_sentence)), " ".join(_words(changed))
    if not a or not b:
        return False
    if a in b or b in a:
        return True
    words = a.split()
    return sum(w in set(b.split()) for w in words) / len(words) >= 0.6


def mechanism(claim: dict) -> str:
    """What turned the claim into contradicted/unsupported: the model or a code check."""
    if claim.get("model_label") in FLAGGED:
        return "model"
    reason, notes = claim.get("reason", ""), " ".join(claim.get("notes", []))
    if "does not fit" in reason or ("differs" in reason and "same set to False" in notes):
        return "window"
    if "differs" in reason:
        return "field"
    if "is not in any quote" in reason:
        return "number"
    return "quote"


def classify(plant: dict, verified: dict | None) -> dict:
    """Outcome for one planted error: caught, unverified_only or missed."""
    item = {"ticket": plant["ticket"], "type": plant["type"],
            "original_sentence": plant["original_sentence"], "changed_sentence": plant["changed_sentence"],
            "plant_note": plant.get("note"), "outcome": "missed", "note": None, "mechanism": None, "label": None, "reason": None,
            "final_sentence": None, "action": None}
    if not verified:
        item["note"] = "not verified (error)"
        return item
    changed = plant["changed_sentence"]
    covering = [c for c in verified.get("claims", []) if covers(c["sentence"], changed)]
    flagged = [c for c in covering if c["label"] in FLAGGED]
    unverified = [c for c in covering if c["label"] == UNVERIFIED]
    if flagged:
        claim = flagged[0]
        item.update(outcome="caught", mechanism=mechanism(claim))
        change = next((ch for ch in verified.get("changes", []) if covers(ch["old"], changed)), None)
        if change:
            item.update(final_sentence=change["new"], action=change["action"])
        else:
            item["note"] = "flagged, but the rewriter did not change the sentence"
    elif unverified:
        claim = unverified[0]
        item.update(outcome="unverified_only", mechanism="mechanical")
    elif covering:
        claim = covering[0]
        item["note"] = f"labelled {claim['label']}"
    else:
        claim = None
        item["note"] = "no claim covered the changed sentence"
    if claim:
        item.update(label=claim["label"], reason=claim["reason"])
    return item


def _summary(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "median": None, "max": None, "total": 0}
    return {"mean": round(statistics.mean(values), 6), "median": round(statistics.median(values), 6),
            "max": round(max(values), 6), "total": round(sum(values), 6)}


def cost_latency(results: list[dict]) -> dict:
    """Per-ticket cost and latency for the drafter and for the verifier (check + recheck)."""
    rows = []
    for r in results:
        if not r["drafter"] or not r["verified"]:
            continue
        stages = r["verified"]["stages"].values()
        rows.append({"ticket": r["ticket_id"],
                     "drafter_cost_usd": r["drafter"]["estimated_cost_usd"] or 0.0,
                     "drafter_latency_s": r["drafter"]["latency_s"],
                     "verifier_cost_usd": sum(s["estimated_cost_usd"] or 0.0 for s in stages),
                     "verifier_latency_s": sum(s["latency_s"] for s in stages),
                     "verifier_calls": len(r["verified"]["stages"])})
    keys = ("drafter_cost_usd", "drafter_latency_s", "verifier_cost_usd", "verifier_latency_s")
    return {"per_ticket": rows, "summary": {k: _summary([row[k] for row in rows]) for k in keys}}


def review_notes(results: list[dict], name: str) -> list[dict]:
    return [{"ticket": r["ticket_id"], "set": name,
             "status": r["verified"]["status"] if r["verified"] else "error",
             "review": r["verified"]["review"] if r["verified"] else [],
             "problems": r["verified"]["problems"] if r["verified"] else [r["error"]],
             "changes": [{k: ch[k] for k in ("action", "old", "new")} for ch in r["verified"]["changes"]]
             if r["verified"] else []}
            for r in results]


def clean_flag_rows(results: list[dict]) -> list[dict]:
    """Contradicted and unsupported claims on the clean replies (first pass and recheck)."""
    rows = []
    for result in results:
        verified = result["verified"] or {}
        for name, claims in (("first", verified.get("claims") or []),
                             ("recheck", verified.get("recheck_claims") or [])):
            rows += [{"ticket": result["ticket_id"], "pass": name, "label": c["label"],
                      "sentence": c["sentence"], "reason": c["reason"], "my_judgement": ""}
                     for c in claims if c["label"] in FLAGGED]
    return rows


def write_clean_csv(path, results: list[dict]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(clean_flag_rows(results))


def not_run_reason(error: str) -> str:
    return "not run (API limit)" if "usage limit" in error.lower() else f"not run ({error})"


def split_completed(run: dict, name: str) -> tuple[list[dict], list[dict]]:
    done = [r for r in run["results"] if r["verified"]]
    missing = [{"ticket": r["ticket_id"], "set": name, "reason": not_run_reason(r["error"] or "no result")}
               for r in run["results"] if not r["verified"]]
    return done, missing


def build_report(planted_run: dict, clean_run: dict) -> dict:
    """All numbers are computed on the completed tickets; the others are listed as not run."""
    planted_done, planted_missing = split_completed(planted_run, "planted")
    clean_done, clean_missing = split_completed(clean_run, "clean")
    completed = {name: {"completed": len(done), "of": len(run["results"]),
                        "text": f"{len(done)} of {len(run['results'])} {name} replies"}
                 for name, done, run in (("planted", planted_done, planted_run), ("clean", clean_done, clean_run))}

    items = [classify(r["plant"], r["verified"]) for r in planted_done]
    per_type = {t: Counter() for t in TYPES}
    for item in items:
        per_type[item["type"]][item["outcome"]] += 1
    outcomes = ("caught", "unverified_only", "missed")
    other = []
    for r in planted_done:
        for c in r["verified"].get("claims", []):
            if c["label"] in FLAGGED and not covers(c["sentence"], r["plant"]["changed_sentence"]):
                other.append({"ticket": r["ticket_id"], "label": c["label"], "sentence": c["sentence"],
                              "reason": c["reason"], "plant_note": r["plant"].get("note")})
    status = {name: dict(Counter(r["verified"]["status"] for r in done))
              for name, done in (("planted", planted_done), ("clean", clean_done))}
    return {
        "_label": "Final evaluation report (fictional tickets, synthetic planted errors).",
        "created_at": now(),
        "verifier_model": planted_run["run"]["verifier_model"],
        "completed": completed,
        "not_run": planted_missing + clean_missing,
        "planted": {
            "total": {o: sum(per_type[t][o] for t in TYPES) for o in outcomes},
            "per_type": {t: {o: per_type[t][o] for o in outcomes} for t in TYPES},
            "mechanisms": dict(Counter(i["mechanism"] for i in items if i["mechanism"])),
            "items": items,
            "other_flags": other,
        },
        "clean": {"flags": clean_flag_rows(clean_done)},
        "status": status,
        "review_notes": review_notes(planted_done, "planted") + review_notes(clean_done, "clean"),
        "cost_latency": {"planted": cost_latency(planted_done), "clean": cost_latency(clean_done),
                         "all": cost_latency(planted_done + clean_done)},
        "totals": {"planted": totals(planted_done), "clean": totals(clean_done)},
    }


def print_report(report: dict) -> None:
    p, done = report["planted"], report["completed"]
    print("=" * 78)
    print(f"Completed: {done['planted']['text']}, {done['clean']['text']}")
    for m in report["not_run"]:
        print(f"  {m['set']} {m['ticket']}: {m['reason']}")
    print(f"Planted errors ({report['verifier_model']}, {done['planted']['text']}): {p['total']}")
    for t, counts in p["per_type"].items():
        print(f"  {t:<22} caught {counts['caught']}  unverified only {counts['unverified_only']}  "
              f"missed {counts['missed']}")
    print(f"Mechanisms: {p['mechanisms']}")
    print("\nPer planted item")
    for i in p["items"]:
        print(f"- {i['ticket']} {i['type']}: {i['outcome'].upper()}"
              + (f" via {i['mechanism']}" if i["mechanism"] else "") + (f" ({i['note']})" if i["note"] else ""))
        print(f"    changed: {i['changed_sentence']}")
        print(f"    reason:  {i['reason']}")
        if i["outcome"] == "caught":
            print(f"    {i['action']}: {i['final_sentence']}")
    print(f"\nOther flags in planted replies: {len(p['other_flags'])}")
    print(f"Flags on clean replies ({done['clean']['text']}): {len(report['clean']['flags'])} "
          "(eval/results/final_clean_flags.csv)")
    print(f"Statuses: {report['status']}")
    for name in ("planted", "clean"):
        s = report["cost_latency"][name]["summary"]
        print(f"Cost/latency per ticket ({done[name]['text']}): drafter ${s['drafter_cost_usd']['mean']} / "
              f"{s['drafter_latency_s']['mean']}s, verifier ${s['verifier_cost_usd']['mean']} / "
              f"{s['verifier_latency_s']['mean']}s (means)")


def make_charts(report: dict, out_dir) -> list:
    """Write three PNG charts and return their paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"caught": "#2a7f62", "unverified_only": "#e0a030", "missed": "#c0392b"}
    paths = []

    per_type = report["planted"]["per_type"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bottom = [0] * len(TYPES)
    for outcome, color in colors.items():
        values = [per_type[t][outcome] for t in TYPES]
        ax.bar([t.replace("_", "\n") for t in TYPES], values, bottom=bottom, color=color,
               label=outcome.replace("_", " "))
        bottom = [b + v for b, v in zip(bottom, values)]
    ax.set_ylabel("planted errors")
    ax.set_title(f"Planted errors by type ({report['completed']['planted']['text']})")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    paths.append(out_dir / "final_outcomes.png")
    fig.tight_layout(); fig.savefig(paths[-1], dpi=150); plt.close(fig)

    statuses = ["verified", "rewritten", "needs_review", "needs_agent"]
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.38
    for k, (name, color) in enumerate((("planted", "#4a6fa5"), ("clean", "#9bb0cf"))):
        values = [report["status"][name].get(s, 0) for s in statuses]
        ax.bar([x + (k - 0.5) * width for x in range(len(statuses))], values, width,
               label=report["completed"][name]["text"], color=color)
    ax.set_xticks(range(len(statuses)), [s.replace("_", " ") for s in statuses])
    ax.set_ylabel("replies")
    ax.set_title("Reply status: planted vs clean replies")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    paths.append(out_dir / "final_status.png")
    fig.tight_layout(); fig.savefig(paths[-1], dpi=150); plt.close(fig)

    rows = report["cost_latency"]["all"]["per_ticket"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, metric, unit in ((axes[0], "cost_usd", "USD per ticket"), (axes[1], "latency_s", "seconds per ticket")):
        data = [[r[f"drafter_{metric}"] for r in rows], [r[f"verifier_{metric}"] for r in rows]]
        ax.boxplot(data, tick_labels=["drafter", "verifier"])
        ax.set_ylabel(unit)
        ax.spines[["top", "right"]].set_visible(False)
    n = len(rows)
    axes[0].set_title(f"Cost per ticket ({n} completed)")
    axes[1].set_title(f"Latency per ticket ({n} completed)")
    paths.append(out_dir / "final_cost_latency.png")
    fig.tight_layout(); fig.savefig(paths[-1], dpi=150); plt.close(fig)
    return paths


def _need(path, stage):
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run the '{stage}' stage first.")
    return _read(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    d = sub.add_parser("draft"); d.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("pick"); p.add_argument("--check", action="store_true"); p.add_argument("--overwrite", action="store_true")
    v = sub.add_parser("verify"); v.add_argument("--limit", type=int); v.add_argument("--overwrite", action="store_true")
    v.add_argument("--retry-errors", action="store_true", help="run only the tickets that failed, keep the rest")
    sub.add_parser("report"); sub.add_parser("charts")
    args = parser.parse_args(argv)

    if args.stage in ("draft", "verify") and is_mock():
        print("MOCK_AI is on, but this stage needs the live API. Set MOCK_AI=false in .env.")
        return 1
    try:
        run2_path = results_path(f"{RUN2}.json")
        if args.stage == "draft":
            data = run_drafter(RUN2, overwrite=args.overwrite)
            print(f"Totals: {data['totals']}\nSaved to {run2_path}. Next: pick.")
        elif args.stage == "pick" and not args.check:
            if planted_path().exists() and not args.overwrite:
                raise FileExistsError(f"{planted_path()} already exists; use --overwrite.")
            save_json(planted_path(), pick(_need(run2_path, "draft")))
            print(f"Skeleton saved to {planted_path()}. Write the 30 edits, then run 'pick --check'. STOP.")
        elif args.stage in ("pick", "verify"):
            run2, planted = _need(run2_path, "draft"), _need(planted_path(), "pick")
            errors, warnings = check_planted(planted, run2)
            for w in warnings:
                print(f"warning: {w}")
            for e in errors:
                print(f"error: {e}")
            if errors:
                return 1
            if args.stage == "pick":
                print(f"{len(planted['planted'])} planted errors are valid.")
            else:
                verify_sets(run2, planted, limit=args.limit, overwrite=args.overwrite, retry_errors=args.retry_errors)
        elif args.stage == "report":
            report = build_report(_need(results_path("final_planted.json"), "verify"),
                                  _need(results_path("final_clean.json"), "verify"))
            save_json(results_path("final_report.json"), report)
            clean = _read(results_path("final_clean.json"))
            write_clean_csv(results_path("final_clean_flags.csv"), clean["results"])
            print_report(report)
        elif args.stage == "charts":
            for path in make_charts(_need(results_path("final_report.json"), "report"), project_path("results")):
                print(f"Saved {path}")
    except (FileExistsError, FileNotFoundError) as exc:
        print(exc)
        return 1
    except anthropic.AuthenticationError as exc:
        print(f"Authentication failed - check ANTHROPIC_API_KEY in .env ({exc}).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
