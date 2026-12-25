"""Saves every run with its snapshot, in the project's existing SQLite file."""

from __future__ import annotations

import json
from dataclasses import asdict

from nifty_swing_bot.database import db
from nifty_swing_bot.debate.models import AgentReport, Snapshot, SpecialistReport

SCHEMA = """
CREATE TABLE IF NOT EXISTS debate_runs (
    run_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    exchange TEXT NOT NULL,
    as_of TEXT NOT NULL,
    status TEXT NOT NULL,
    engine TEXT NOT NULL,
    error TEXT,
    snapshot_json TEXT,
    snapshot_sha256 TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS debate_reports (
    run_id TEXT NOT NULL REFERENCES debate_runs(run_id),
    round INTEGER NOT NULL,
    agent TEXT NOT NULL,
    status TEXT NOT NULL,
    report_json TEXT NOT NULL,
    PRIMARY KEY (run_id, round, agent)
);
CREATE TABLE IF NOT EXISTS debate_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES debate_runs(run_id),
    logged_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    actor TEXT NOT NULL,
    event TEXT NOT NULL,
    detail TEXT
);
"""


class RunStore:
    def __init__(self, db_path=None):
        self.db_path = db_path
        with db.session(db_path) as conn:
            conn.executescript(SCHEMA)

    def start(self, run_id: str, symbol: str, exchange: str, as_of: str, engine: str) -> None:
        with db.session(self.db_path) as conn:
            conn.execute(
                "INSERT INTO debate_runs (run_id, symbol, exchange, as_of, status, engine) "
                "VALUES (?, ?, ?, ?, 'running', ?)", (run_id, symbol, exchange, as_of, engine))

    def save_snapshot(self, run_id: str, snapshot: Snapshot, digest: str) -> None:
        with db.session(self.db_path) as conn:
            conn.execute(
                "UPDATE debate_runs SET snapshot_json = ?, snapshot_sha256 = ? WHERE run_id = ?",
                (json.dumps(snapshot.as_dict(), sort_keys=True), digest, run_id))

    def finish(self, run_id: str, status: str, error: str | None = None) -> None:
        with db.session(self.db_path) as conn:
            conn.execute("UPDATE debate_runs SET status = ?, error = ? WHERE run_id = ?",
                         (status, error, run_id))

    def save_report(self, run_id: str, round_no: int, report: AgentReport | SpecialistReport) -> None:
        self.save_record(run_id, round_no, report.agent, report.status, asdict(report))

    def save_record(self, run_id: str, round_no: int, agent: str, status: str, body: dict) -> None:
        with db.session(self.db_path) as conn:
            conn.execute(
                "INSERT INTO debate_reports (run_id, round, agent, status, report_json) "
                "VALUES (?, ?, ?, ?, ?)", (run_id, round_no, agent, status, json.dumps(body)))

    def log(self, run_id: str, actor: str, event: str, detail: str = "") -> None:
        with db.session(self.db_path) as conn:
            conn.execute("INSERT INTO debate_logs (run_id, actor, event, detail) VALUES (?, ?, ?, ?)",
                         (run_id, actor, event, detail))

    def load(self, run_id: str) -> dict | None:
        with db.session(self.db_path) as conn:
            run = conn.execute("SELECT * FROM debate_runs WHERE run_id = ?", (run_id,)).fetchone()
            if run is None:
                return None
            reports = conn.execute(
                "SELECT round, agent, report_json FROM debate_reports WHERE run_id = ? "
                "ORDER BY round, agent", (run_id,)).fetchall()
            logs = conn.execute(
                "SELECT logged_at, actor, event, detail FROM debate_logs WHERE run_id = ? ORDER BY id",
                (run_id,)).fetchall()
        out = dict(run)
        out["snapshot"] = json.loads(out.pop("snapshot_json") or "null")
        out["reports"] = [{"round": r["round"], "agent": r["agent"], **json.loads(r["report_json"])} for r in reports]
        out["logs"] = [dict(r) for r in logs]
        return out

    def recent(self, limit: int = 20) -> list[dict]:
        with db.session(self.db_path) as conn:
            return [dict(r) for r in conn.execute(
                "SELECT run_id, symbol, exchange, as_of, status, engine, created_at FROM debate_runs "
                "ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,))]
