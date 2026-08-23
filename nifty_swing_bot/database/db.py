"""
Section 37: SQLite persistence layer.

One connection helper + a straightforward schema covering every table the
spec calls for. Kept intentionally simple (stdlib sqlite3, no ORM) so the
rest of the app can depend on plain dict-like rows.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager

from nifty_swing_bot import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS stocks (
    symbol TEXT PRIMARY KEY,
    name TEXT,
    sector TEXT,
    added_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS ohlcv (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL, volume REAL,
    PRIMARY KEY (symbol, timeframe, timestamp)
);

CREATE TABLE IF NOT EXISTS liquidity (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    level_type TEXT,
    side TEXT,
    price REAL,
    created_at TEXT,
    confirmed_at TEXT,
    star_rank INTEGER,
    swept INTEGER DEFAULT 0,
    swept_at TEXT,
    sweep_price REAL
);

CREATE TABLE IF NOT EXISTS structure_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    event_type TEXT,
    broken_price REAL,
    timestamp TEXT,
    previous_structure TEXT,
    new_structure TEXT,
    displacement_confirmed INTEGER,
    candle_close REAL
);

CREATE TABLE IF NOT EXISTS fvg (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    high REAL, low REAL, midpoint REAL, size REAL, atr_normalized_size REAL,
    created_at TEXT, tap_time TEXT, filled INTEGER DEFAULT 0, filled_at TEXT
);

CREATE TABLE IF NOT EXISTS order_blocks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    high REAL, low REAL, time TEXT,
    displacement_time TEXT, structure_break_time TEXT,
    mitigated INTEGER DEFAULT 0, mitigated_at TEXT
);

CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    as_of TEXT,
    state TEXT,
    decision TEXT,
    grade TEXT,
    score REAL,
    entry REAL, stop_loss REAL, target REAL, risk_reward REAL, quantity INTEGER,
    reasons TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS backtest_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    symbol TEXT NOT NULL,
    entry_time TEXT, entry_price REAL,
    stop_loss REAL, target REAL, planned_rr REAL,
    exit_time TEXT, exit_price REAL, exit_reason TEXT,
    actual_r REAL, pnl REAL, quantity INTEGER,
    gap_bucket TEXT, gap_pct REAL,
    grade TEXT, score REAL
);

CREATE TABLE IF NOT EXISTS live_signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    state TEXT, decision TEXT, grade TEXT, score REAL,
    entry REAL, stop_loss REAL, target REAL, risk_reward REAL,
    detected_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS trade_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    backtest_trade_id INTEGER,
    symbol TEXT,
    result TEXT,  -- WIN | LOSS | BREAKEVEN
    r_multiple REAL,
    closed_at TEXT
);

CREATE TABLE IF NOT EXISTS gap_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    date TEXT,
    prev_close REAL, open_price REAL, gap_pct REAL,
    direction TEXT, classification TEXT
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


def get_connection(db_path=None) -> sqlite3.Connection:
    path = db_path or config.DB_PATH
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path=None) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA)


@contextmanager
def session(db_path=None):
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def upsert_stock(conn, symbol: str, name: str = None, sector: str = None) -> None:
    conn.execute(
        "INSERT INTO stocks (symbol, name, sector) VALUES (?, ?, ?) "
        "ON CONFLICT(symbol) DO UPDATE SET name=excluded.name, sector=excluded.sector",
        (symbol, name, sector),
    )


def save_ohlcv(conn, symbol: str, timeframe: str, df) -> None:
    rows = []
    for idx, row in df.iterrows():
        rows.append((symbol, timeframe, str(idx), float(row["open"]), float(row["high"]),
                      float(row["low"]), float(row["close"]), float(row["volume"])))
    conn.executemany(
        "INSERT OR REPLACE INTO ohlcv (symbol, timeframe, timestamp, open, high, low, close, volume) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )


def save_signal(conn, result) -> int:
    setup = result.setup
    cur = conn.execute(
        "INSERT INTO signals (symbol, as_of, state, decision, grade, score, entry, stop_loss, "
        "target, risk_reward, quantity, reasons) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            result.symbol, str(result.as_of), result.state, result.decision,
            result.score.grade if result.score else None,
            result.score.total if result.score else None,
            setup.entry if setup else None,
            setup.stop_loss if setup else None,
            setup.target if setup else None,
            setup.risk_reward if setup else None,
            setup.quantity if setup else None,
            json.dumps(result.reasons),
        ),
    )
    return cur.lastrowid


def save_backtest_trade(conn, run_id: str, trade: dict) -> int:
    cur = conn.execute(
        "INSERT INTO backtest_trades (run_id, symbol, entry_time, entry_price, stop_loss, target, "
        "planned_rr, exit_time, exit_price, exit_reason, actual_r, pnl, quantity, gap_bucket, "
        "gap_pct, grade, score) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            run_id, trade["symbol"], str(trade["entry_time"]), trade["entry_price"],
            trade["stop_loss"], trade["target"], trade["planned_rr"],
            str(trade.get("exit_time")) if trade.get("exit_time") is not None else None,
            trade.get("exit_price"), trade.get("exit_reason"), trade.get("actual_r"),
            trade.get("pnl"), trade.get("quantity"), trade.get("gap_bucket"),
            trade.get("gap_pct"), trade.get("grade"), trade.get("score"),
        ),
    )
    return cur.lastrowid


def get_setting(conn, key: str, default=None):
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_setting(conn, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO settings (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, str(value)),
    )
