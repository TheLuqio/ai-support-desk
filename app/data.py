"""Saved results for the review page: test tickets, run2 drafts and verified replies."""
import difflib
import json
import re
from pathlib import Path

from pipeline.shop_data import get_order
from pipeline.verifier import TAG

STATUSES = ("verified", "rewritten", "needs_review", "needs_agent")
NOT_RUN = "not run"
FLAGGED = ("contradicted", "unsupported")
RUN2_FILE = "baseline_run2.json"
RESULT_FILES = {"planted": "final_planted.json", "clean": "final_clean.json"}

STATUS_NAMES = {
    "verified": "OK to send", "rewritten": "Corrected by checker",
    "needs_review": "Please double-check", "needs_agent": "Needs a person",
    NOT_RUN: "Not checked yet", "all": "All tickets", "planted": "Test: planted errors",
}
LABEL_NAMES = {
    "contradicted": "Wrong", "unsupported": "Not in our policies",
    "unverified": "Please double-check", "supported": "OK",
}

_CITATION = re.compile(r"[ \t]*" + TAG.pattern, re.IGNORECASE)

FRIENDLY_REASONS = [
    ("no source given", "No policy section supports this."),
    ("not copied", "The checker couldn't match this word for word with the policy."),
    ("do not state", "The checker couldn't match this word for word with the policy."),
    ("quote not found", "The quoted policy text couldn't be found."),
    ("is not in any quote or the order lines", "This number doesn't appear in our policies or the order."),
]

_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def _read(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_saved(results_dir: Path) -> dict[str, dict]:
    """{ticket id: saved draft and verified result}; tickets missing from the files are absent."""
    saved: dict[str, dict] = {}
    run2 = _read(results_dir / RUN2_FILE) or {"results": []}
    for row in run2["results"]:
        draft = row.get("draft") or {}
        saved[row["ticket"]["id"]] = {"draft": draft, "body": draft.get("body", ""), "set": None,
                                      "plant": None, "verified": None, "error": row.get("error")}
    for name, file in RESULT_FILES.items():
        data = _read(results_dir / file) or {"results": []}
        for row in data["results"]:
            entry = saved.setdefault(row["ticket_id"], {"draft": {}, "body": ""})
            entry.update(set=name, plant=row.get("plant"), body=row.get("body") or entry["body"],
                         verified=row.get("verified"), error=row.get("error"))
    return saved


def status_of(entry: dict | None, live: dict | None = None) -> str:
    if live:
        return live["result"]["status"]
    if entry and entry.get("verified"):
        return entry["verified"]["status"]
    return NOT_RUN


def ticket_list(tickets: list[dict], saved: dict, live: dict, decisions: dict) -> list[dict]:
    """One row per ticket for the left-hand list."""
    rows = []
    for ticket in tickets:
        entry = saved.get(ticket["id"])
        decision = decisions.get(ticket["id"])
        rows.append({
            "id": ticket["id"],
            "expected": ticket["expected"],
            "status": status_of(entry, live.get(ticket["id"])),
            "planted": bool(entry and entry.get("plant")),
            "live": ticket["id"] in live,
            "preview": ticket["message"][:90],
            "decision": decision["decision"] if decision else None,
        })
    return rows


def strip_citations(text: str) -> str:
    return _CITATION.sub("", text)


def friendly_reason(reason: str) -> str:
    lowered = reason.lower()
    for marker, text in FRIENDLY_REASONS:
        if marker in lowered:
            return text
    return reason


_STILL = re.compile(r"^Still (\w+) after rewriting: '(.*)' \((.*)\)$", re.DOTALL)
_STILL_WORDS = {"unsupported": "not supported", "contradicted": "wrong"}


def friendly_problem(problem: str) -> dict:
    """{'text', 'original'}: a problem line in plain words, keeping the original."""
    match = _STILL.match(problem.strip())
    if not match:
        return {"text": problem, "original": problem}
    label, claim, reason = match.groups()
    text = (f"Still {_STILL_WORDS.get(label, label)} after correcting: "
            f"{friendly_reason(reason).rstrip('.')} ('{claim}').")
    return {"text": text, "original": problem}


def _norm(text: str) -> str:
    return " ".join(text.split()).lower()


def sentences(body: str) -> list[list[str]]:
    return [[s for s in _SENTENCE.split(p.strip()) if s]
            for p in _PARAGRAPH.split(body.strip()) if p.strip()]


def _same_sentence(a: str, b: str) -> bool:
    a, b = _norm(a), _norm(b)
    return bool(a and b) and (a == b or (min(len(a), len(b)) > 20 and (a in b or b in a)))


def compare(old: str, new: str, planted: str | None = None) -> tuple[list, list]:
    """Both bodies as paragraphs of {text, changed, planted}, changed sentences marked."""
    a, b = sentences(old), sentences(new)
    flat_a = [_norm(s) for p in a for s in p]
    flat_b = [_norm(s) for p in b for s in p]
    changed_a, changed_b = set(), set()
    matcher = difflib.SequenceMatcher(None, flat_a, flat_b, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            changed_a.update(range(i1, i2))
            changed_b.update(range(j1, j2))

    def regroup(paragraphs, changed):
        out, k = [], 0
        for paragraph in paragraphs:
            row = []
            for s in paragraph:
                row.append({"text": s, "changed": k in changed,
                            "planted": bool(planted) and _same_sentence(s, planted)})
                k += 1
            out.append(row)
        return out

    return regroup(a, changed_a), regroup(b, changed_b)


def _change_for(claim: dict, changes: list[dict]) -> dict | None:
    sentence = _norm(claim.get("sentence", ""))
    for change in changes:
        old = _norm(change["old"])
        if sentence and (sentence in old or old in sentence):
            return change
    return None


def claim_rows(claims: list[dict], changes: list[dict]) -> list[dict]:
    """Claims for display: flagged first, then unverified, then supported."""
    order = {"contradicted": 0, "unsupported": 0, "unverified": 1, "supported": 2}
    rows = []
    for claim in claims:
        label = claim.get("label", "unsupported")
        rows.append({
            "label": label,
            "sentence": claim.get("sentence", ""),
            "reason": claim.get("reason", ""),
            "friendly_reason": friendly_reason(claim.get("reason", "")),
            "quotes": claim.get("quotes") or [],
            "notes": claim.get("notes") or [],
            "change": _change_for(claim, changes) if label in FLAGGED else None,
        })
    return sorted(rows, key=lambda r: order.get(r["label"], 0))


def order_summary(order_id: str | None) -> dict:
    """Short order facts for the agent, or a note when there is no matching order."""
    if not order_id:
        return {"missing": "No order number in this ticket."}
    order = get_order(order_id)
    if not order:
        return {"missing": f"Order {order_id} is not in the order records."}
    facts = [
        ("Customer", f"{order['customer_first_name']} ({order['country']})"),
        ("Status", order["status"]),
        ("Items", ", ".join(f"{i['quantity']} × {i['name']}" for i in order["items"])),
        ("Total", f"EUR {order['total']:.2f} (shipping EUR {order['shipping_cost']:.2f}, "
                  f"{order['shipping_method']})"),
        ("Payment", order["payment_method"]),
    ]
    if order.get("carrier"):
        facts.append(("Carrier", f"{order['carrier']} {order.get('tracking_number') or ''}".strip()))
    dates = [(label, order.get(key)) for label, key in (
        ("ordered", "order_date"), ("shipped", "shipped_date"), ("delivered", "delivered_date"),
        ("cancelled", "cancelled_date"))]
    facts.append(("Dates", ", ".join(f"{label} {value}" for label, value in dates if value)))
    if order.get("return_received"):
        facts.append(("Return received", str(order["return_received"])))
    if order.get("refund"):
        facts.append(("Refund", json.dumps(order["refund"]) if isinstance(order["refund"], dict)
                      else str(order["refund"])))
    if order.get("customer_note"):
        facts.append(("Note", order["customer_note"]))
    return {"id": order["order_id"], "facts": facts}


def ticket_view(ticket: dict, entry: dict | None, live: dict | None, disclosure: str) -> dict:
    """Everything the right-hand panel shows for one ticket."""
    entry = entry or {}
    plant = None if live else entry.get("plant")
    if live:
        verified = live["result"]
        draft_body, subject, agent_note = verified["baseline_body"], verified["subject"], verified["agent_note"]
    else:
        verified = entry.get("verified")
        draft = entry.get("draft") or {}
        draft_body, subject, agent_note = entry.get("body", ""), draft.get("subject"), draft.get("agent_note")

    view = {
        "ticket": ticket,
        "order": order_summary(ticket.get("order_id")),
        "source": "live" if live else ("saved" if verified else None),
        "live_at": live["run_at"] if live else None,
        "set": None if live else entry.get("set"),
        "plant": plant,
        "status": status_of(entry, live),
        "error": None if live else entry.get("error"),
        "subject": subject,
        "agent_note": agent_note,
        "draft_body": draft_body,
        "final_body": "",
        "final_text": "",
        "claims": [],
        "recheck": None,
        "problems": [],
        "compare": None,
        "disclosure": disclosure,
    }
    if not verified:
        return view

    final = verified.get("final_body") or ""
    view.update(final_body=final, final_text=strip_citations(final),
                problems=[friendly_problem(x) for x in verified.get("problems") or []],
                claims=claim_rows(verified.get("claims") or [], verified.get("changes") or []))
    if verified.get("recheck_claims") is not None:
        rows = claim_rows(verified["recheck_claims"], [])
        view["recheck"] = {"status": verified.get("recheck_status"),
                           "open": [r for r in rows if r["label"] != "supported"]}
    elif verified.get("recheck_status"):
        view["recheck"] = {"status": verified["recheck_status"], "open": []}
    body_only = final.removesuffix(disclosure).rstrip() if disclosure else final
    old, new = compare(draft_body, body_only, plant["changed_sentence"] if plant else None)
    view["compare"] = {"old": old, "new": new,
                       "changed": sum(s["changed"] for p in new for s in p)}
    return view
