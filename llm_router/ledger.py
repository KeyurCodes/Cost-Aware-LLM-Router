"""Per-request token and cost accounting, stored in SQLite.

Every model call is one row, including calls that were escalated past or failed, so spend
can be attributed by model, by task, and to the escalations that caused it.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    request_id TEXT NOT NULL,
    task TEXT NOT NULL,
    model TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    outcome TEXT NOT NULL,          -- accepted | escalated | error
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    latency_ms REAL NOT NULL,
    confidence REAL,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS calls_request ON calls(request_id);
"""


@dataclass
class CallRecord:
    request_id: str
    task: str
    model: str
    attempt: int
    outcome: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    confidence: float | None = None
    detail: str = ""


class Ledger:
    def __init__(self, path: str = ":memory:"):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.executescript(SCHEMA)

    def record(self, r: CallRecord) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO calls (ts, request_id, task, model, attempt, outcome, prompt_tokens, completion_tokens,"
                " cost_usd, latency_ms, confidence, detail) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (time.time(), r.request_id, r.task, r.model, r.attempt, r.outcome, r.prompt_tokens,
                 r.completion_tokens, r.cost_usd, r.latency_ms, r.confidence, r.detail),
            )
            self._db.commit()

    def spend(self, by: str = "model", since: float | None = None) -> list[dict]:
        if by not in ("model", "task", "outcome"):
            raise ValueError("by must be model, task or outcome")
        where, params = ("WHERE ts >= ?", (since,)) if since else ("", ())
        with self._lock:
            rows = self._db.execute(
                f"SELECT {by}, COUNT(*), SUM(prompt_tokens), SUM(completion_tokens), SUM(cost_usd), AVG(latency_ms)"
                f" FROM calls {where} GROUP BY {by} ORDER BY SUM(cost_usd) DESC",
                params,
            ).fetchall()
        return [
            {by: k, "calls": n, "prompt_tokens": pt or 0, "completion_tokens": ct or 0,
             "cost_usd": round(c or 0.0, 6), "avg_latency_ms": round(l or 0.0, 1)}
            for k, n, pt, ct, c, l in rows
        ]

    def request(self, request_id: str) -> list[dict]:
        with self._lock:
            cur = self._db.execute("SELECT * FROM calls WHERE request_id = ? ORDER BY id", (request_id,))
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
