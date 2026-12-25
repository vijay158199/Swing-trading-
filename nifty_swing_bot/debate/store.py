"""Saves every run with its snapshot, in the project's existing SQLite file."""

from __future__ import annotations

import json
import uuid
import zlib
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
CREATE TABLE IF NOT EXISTS debate_backtests (
    run_id TEXT PRIMARY KEY,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    symbols_json TEXT NOT NULL,
    cost_pct REAL NOT NULL,
    summary_json TEXT NOT NULL,
    trades_json TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS debate_watchlist (
    symbol TEXT NOT NULL,
    exchange TEXT NOT NULL,
    added_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (symbol, exchange)
);
"""
SETTINGS = ("debate_engine", "debate_model", "debate_effort")


class RunStore:
    def __init__(self, db_path=None):
        self.db_path = db_path
        db.init_db(db_path)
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
                (zlib.compress(json.dumps(snapshot.as_dict(), sort_keys=True).encode()), digest, run_id))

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
        raw = out.pop("snapshot_json") or "null"  # runs saved by the first version are plain text
        out["snapshot"] = json.loads(zlib.decompress(raw) if isinstance(raw, bytes) else raw)
        out["reports"] = [{"round": r["round"], "agent": r["agent"], **json.loads(r["report_json"])} for r in reports]
        out["logs"] = [dict(r) for r in logs]
        return out

    def recent(self, limit: int = 20) -> list[dict]:
        with db.session(self.db_path) as conn:
            return [dict(r) for r in conn.execute(
                "SELECT run_id, symbol, exchange, as_of, status, engine, created_at FROM debate_runs "
                "ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,))]

    def verdicts(self, limit: int = 200) -> list[dict]:
        """Finished debates with their decision, newest first."""
        with db.session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT r.run_id, r.symbol, r.exchange, r.as_of, r.status, r.engine, p.report_json "
                "FROM debate_runs r JOIN debate_reports p ON p.run_id = r.run_id AND p.round = 4 "
                "ORDER BY r.as_of DESC, r.rowid DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["decision"] = json.loads(item.pop("report_json"))
            out.append(item)
        return out

    def save_backtest(self, start, end, symbols: list[str], cost_pct: float, summary: dict,
                      trades: list[dict]) -> str:
        run_id = uuid.uuid4().hex
        with db.session(self.db_path) as conn:
            conn.execute(
                "INSERT INTO debate_backtests (run_id, start_date, end_date, symbols_json, cost_pct, "
                "summary_json, trades_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, str(start), str(end), json.dumps(symbols), cost_pct, json.dumps(summary),
                 json.dumps(trades)))
        return run_id

    def backtests(self) -> list[dict]:
        with db.session(self.db_path) as conn:
            rows = conn.execute("SELECT * FROM debate_backtests ORDER BY rowid DESC").fetchall()
        return [{**{k: r[k] for k in ("run_id", "start_date", "end_date", "cost_pct", "created_at")},
                 "symbols": json.loads(r["symbols_json"]), "summary": json.loads(r["summary_json"]),
                 "trades": json.loads(r["trades_json"])} for r in rows]

    def watchlist(self) -> list[tuple[str, str]]:
        with db.session(self.db_path) as conn:
            return [(r["symbol"], r["exchange"]) for r in conn.execute(
                "SELECT symbol, exchange FROM debate_watchlist ORDER BY symbol, exchange")]

    def watch(self, symbol: str, exchange: str) -> None:
        with db.session(self.db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO debate_watchlist (symbol, exchange) VALUES (?, ?)",
                         (symbol, exchange))

    def unwatch(self, symbol: str, exchange: str) -> None:
        with db.session(self.db_path) as conn:
            conn.execute("DELETE FROM debate_watchlist WHERE symbol = ? AND exchange = ?", (symbol, exchange))

    def settings(self) -> dict[str, str | None]:
        """Choices made on the Agent Settings page. None means .env or the default decides."""
        with db.session(self.db_path) as conn:
            return {k.removeprefix("debate_"): db.get_setting(conn, k) for k in SETTINGS}

    def save_settings(self, engine: str, model: str, effort: str) -> None:
        with db.session(self.db_path) as conn:
            for key, value in zip(SETTINGS, (engine, model, effort)):
                db.set_setting(conn, key, value)


class NullStore:
    """Keeps nothing. A backtest runs thousands of debates and saves only its trades."""

    def start(self, *args) -> None: ...
    def save_snapshot(self, *args) -> None: ...
    def finish(self, *args) -> None: ...
    def save_report(self, *args) -> None: ...
    def save_record(self, *args) -> None: ...
    def log(self, *args) -> None: ...
