"""One-page review app: the agent reads each verified reply, then approves, edits or escalates it."""
import os
import secrets
from dataclasses import asdict
from pathlib import Path

import anthropic
from flask import Flask, abort, flash, jsonify, redirect, render_template, request, url_for

from app import db
from app.data import (LABEL_NAMES, NOT_RUN, STATUS_NAMES, STATUSES, load_saved, status_of,
                      ticket_list, ticket_view)
from pipeline.config import ROOT, is_mock, load_config, project_path
from pipeline.run import handle_ticket
from pipeline.shop_data import get_ticket, load_tickets

FILTERS = ("all",) + STATUSES + (NOT_RUN, "planted")


def live_mode() -> tuple[bool, str]:
    if is_mock():
        return False, "Live runs are off: MOCK_AI=true in .env."
    if not os.getenv("ANTHROPIC_API_KEY", "").strip():
        return False, "Live runs are off: no ANTHROPIC_API_KEY in .env."
    return True, "Runs the drafter and the verifier on the Claude API (about USD 0.05-0.15 per ticket)."


def _matches(row: dict, wanted: str) -> bool:
    if wanted == "all":
        return True
    if wanted == "planted":
        return row["planted"]
    return row["status"] == wanted


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(16),
        DATABASE=str(ROOT / load_config()["paths"]["app_db"]),
        RESULTS_DIR=str(project_path("results")),
    )
    if test_config:
        app.config.update(test_config)
    app.jinja_env.filters["status_name"] = lambda s: STATUS_NAMES.get(s, s)
    app.jinja_env.filters["label_name"] = lambda s: LABEL_NAMES.get(s, s)

    def database() -> str:
        return app.config["DATABASE"]

    @app.get("/")
    def index():
        """Show the ticket list and the selected ticket."""
        tickets = load_tickets()
        saved = load_saved(Path(app.config["RESULTS_DIR"]))
        live = db.latest_live_runs(database())
        latest = db.latest_decisions(database())
        rows = ticket_list(tickets, saved, live, latest)

        wanted = request.args.get("status", "all")
        if wanted not in FILTERS:
            wanted = "all"
        shown = [r for r in rows if _matches(r, wanted)]
        counts = {f: sum(_matches(r, f) for r in rows) for f in FILTERS}

        ticket_id = request.args.get("ticket") or (shown[0]["id"] if shown else tickets[0]["id"])
        try:
            ticket = get_ticket(ticket_id)
        except KeyError:
            abort(404)
        use_saved = request.args.get("source") == "saved"
        live_run = None if use_saved else live.get(ticket_id)
        view = ticket_view(ticket, saved.get(ticket_id), live_run, load_config()["disclosure"])
        history = db.decisions_for(database(), ticket_id)
        allowed, reason = live_mode()
        return render_template(
            "index.html", rows=shown, counts=counts, wanted=wanted, filters=FILTERS,
            view=view, history=history, decision=history[0] if history else None,
            has_live=ticket_id in live, use_saved=use_saved,
            saved_status=status_of(saved.get(ticket_id)),
            live_allowed=allowed, live_reason=reason, shop=load_config()["shop"]["name"])

    @app.post("/tickets/<ticket_id>/decision")
    def decide(ticket_id: str):
        """Save the agent's approve, edit or escalate decision."""
        try:
            get_ticket(ticket_id)
        except KeyError:
            abort(404)
        data = request.get_json(silent=True) or request.form
        decision, reply = data.get("decision", ""), (data.get("reply") or "").strip()
        if decision not in db.DECISIONS:
            return jsonify(error=f"Unknown decision {decision!r}."), 400
        if decision != "escalated" and not reply:
            return jsonify(error="The reply is empty."), 400
        row = db.add_decision(database(), ticket_id, decision, reply, data.get("source"))
        return jsonify(row)

    @app.post("/tickets/<ticket_id>/run")
    def run_live(ticket_id: str):
        """Run the pipeline live on one ticket and save the result."""
        try:
            ticket = get_ticket(ticket_id)
        except KeyError:
            abort(404)
        allowed, reason = live_mode()
        if not allowed:
            return reason, 403
        try:
            result = handle_ticket(ticket)
        except anthropic.APIError as exc:
            flash(f"Live run failed: {type(exc).__name__}: {exc}", "error")
        else:
            db.add_live_run(database(), ticket_id, asdict(result))
            flash(f"Live run finished: {STATUS_NAMES[result.status]}, USD {result.estimated_cost_usd or 0:.4f}, "
                  f"{result.latency_s:.0f} s.", "info")
        return redirect(url_for("index", ticket=ticket_id, status=request.args.get("status", "all")))

    return app
