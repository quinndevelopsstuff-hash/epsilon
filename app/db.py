"""SQLite storage. All game state lives here; every query is parameterized."""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS players (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    username              TEXT    NOT NULL,
    username_lower        TEXT    NOT NULL UNIQUE,
    password_hash         TEXT    NOT NULL,
    auth_version          INTEGER NOT NULL DEFAULT 1,
    created_at            TEXT    NOT NULL DEFAULT (datetime('now')),
    bankroll_cents        INTEGER NOT NULL,
    lifetime_profit_cents INTEGER NOT NULL DEFAULT 0,
    spins                 INTEGER NOT NULL DEFAULT 0,
    resets                INTEGER NOT NULL DEFAULT 0,
    recent_payouts        TEXT    NOT NULL DEFAULT '[]'
);

-- One row per agent. kind names the agent class; state is its JSON snapshot.
-- Later phases can add more agents per player (blackjack, manager...).
CREATE TABLE IF NOT EXISTS agents (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id  INTEGER NOT NULL REFERENCES players(id) ON DELETE CASCADE,
    game       TEXT    NOT NULL DEFAULT 'slots',
    kind       TEXT    NOT NULL,
    state      TEXT    NOT NULL,
    updated_at TEXT    NOT NULL DEFAULT (datetime('now')),
    UNIQUE (player_id, game)
);

-- Learning curve: rolling return over the last N spins, sampled every few spins.
CREATE TABLE IF NOT EXISTS curve_points (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id      INTEGER NOT NULL REFERENCES players(id) ON DELETE CASCADE,
    spins          INTEGER NOT NULL,
    rolling_return REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_curve_player ON curve_points (player_id, spins);
"""


def connect(path: Path | str) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10, isolation_level=None)  # autocommit; explicit BEGIN for transactions
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 10000")
    return conn


def init_db(path: Path | str) -> None:
    conn = connect(path)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)
    finally:
        conn.close()
