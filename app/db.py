"""SQLite store for agent decisions and live runs (app.db, never committed)."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

DECISIONS = ("approved", "edited", "escalated")

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    reply TEXT NOT NULL,
    source TEXT,
    decided_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS live_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT NOT NULL,
    run_at TEXT NOT NULL,
    result TEXT NOT NULL
);
"""


def _connect(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def add_decision(path: str, ticket_id: str, decision: str, reply: str, source: str | None) -> dict:
    """Store one decision with a timestamp and return it."""
    if decision not in DECISIONS:
        raise ValueError(f"unknown decision {decision!r}")
    row = {"ticket_id": ticket_id, "decision": decision, "reply": reply,
           "source": source, "decided_at": now()}
    with closing(_connect(path)) as con, con:
        con.execute("INSERT INTO decisions (ticket_id, decision, reply, source, decided_at) "
                    "VALUES (:ticket_id, :decision, :reply, :source, :decided_at)", row)
    return row


def decisions_for(path: str, ticket_id: str) -> list[dict]:
    with closing(_connect(path)) as con:
        rows = con.execute("SELECT * FROM decisions WHERE ticket_id = ? ORDER BY id DESC",
                           (ticket_id,)).fetchall()
    return [dict(r) for r in rows]


def latest_decisions(path: str) -> dict[str, dict]:
    with closing(_connect(path)) as con:
        rows = con.execute("SELECT * FROM decisions WHERE id IN "
                           "(SELECT MAX(id) FROM decisions GROUP BY ticket_id)").fetchall()
    return {r["ticket_id"]: dict(r) for r in rows}


def add_live_run(path: str, ticket_id: str, result: dict) -> None:
    with closing(_connect(path)) as con, con:
        con.execute("INSERT INTO live_runs (ticket_id, run_at, result) VALUES (?, ?, ?)",
                    (ticket_id, now(), json.dumps(result)))


def latest_live_runs(path: str) -> dict[str, dict]:
    with closing(_connect(path)) as con:
        rows = con.execute("SELECT * FROM live_runs WHERE id IN "
                           "(SELECT MAX(id) FROM live_runs GROUP BY ticket_id)").fetchall()
    return {r["ticket_id"]: {"run_at": r["run_at"], "result": json.loads(r["result"])} for r in rows}
