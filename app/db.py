"""SQLite storage. All game state lives here; every query is parameterized.

The schema is versioned. `init_db` creates a new database at version 1 (the Phase 1
schema) and then runs every migration in order, so new and upgraded databases go
through the same steps. Before migrating an existing database it saves a backup
next to it (e.g. data/epsilon.db.v1.bak).
"""
from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

# Phase 1 schema, exactly as shipped. Never edit: change the schema with a migration.
SCHEMA_V1 = """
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

CREATE TABLE IF NOT EXISTS agents (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id  INTEGER NOT NULL REFERENCES players(id) ON DELETE CASCADE,
    game       TEXT    NOT NULL DEFAULT 'slots',
    kind       TEXT    NOT NULL,
    state      TEXT    NOT NULL,
    updated_at TEXT    NOT NULL DEFAULT (datetime('now')),
    UNIQUE (player_id, game)
);

CREATE TABLE IF NOT EXISTS curve_points (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id      INTEGER NOT NULL REFERENCES players(id) ON DELETE CASCADE,
    spins          INTEGER NOT NULL,
    rolling_return REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_curve_player ON curve_points (player_id, spins);
"""


def _migrate_v2(conn: sqlite3.Connection) -> None:
    """Phase 2: upgrades, a second agent slot, per-agent curves, active/away time, stage clear time."""
    for column in (
        "active_seconds REAL NOT NULL DEFAULT 0",      # game seconds played while online
        "away_seconds REAL NOT NULL DEFAULT 0",        # pending "welcome back" summary
        "away_spins INTEGER NOT NULL DEFAULT 0",
        "away_profit_cents INTEGER NOT NULL DEFAULT 0",
        "last_tick_at REAL",                           # unix time of the last tick, for restart catch-up
        "stage1_seconds REAL",                         # active_seconds when Stage 1 was cleared
        "explore_floor REAL",                          # NULL = the default floor
    ):
        conn.execute(f"ALTER TABLE players ADD COLUMN {column}")

    conn.execute("""
        CREATE TABLE upgrades (
            player_id INTEGER NOT NULL REFERENCES players(id) ON DELETE CASCADE,
            name      TEXT    NOT NULL,
            level     INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (player_id, name)
        )""")

    # agents: one row per (player, game, slot). SQLite can't drop a UNIQUE constraint, so rebuild.
    conn.execute("""
        CREATE TABLE agents_v2 (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            player_id      INTEGER NOT NULL REFERENCES players(id) ON DELETE CASCADE,
            game           TEXT    NOT NULL DEFAULT 'slots',
            slot           INTEGER NOT NULL DEFAULT 0,
            kind           TEXT    NOT NULL,
            state          TEXT    NOT NULL,
            spins          INTEGER NOT NULL DEFAULT 0,
            spin_credit    REAL    NOT NULL DEFAULT 0,
            recent_returns TEXT    NOT NULL DEFAULT '[]',
            updated_at     TEXT    NOT NULL DEFAULT (datetime('now')),
            UNIQUE (player_id, game, slot)
        )""")
    rows = conn.execute(
        """SELECT a.id, a.player_id, a.game, a.kind, a.state, a.updated_at, p.spins, p.recent_payouts
           FROM agents a JOIN players p ON p.id = a.player_id""").fetchall()
    for r in rows:
        # Phase 1 stored payouts in cents at a fixed $1 bet; Phase 2 stores return per $1 so bets can vary.
        returns = [round(c / 100, 4) for c in json.loads(r["recent_payouts"] or "[]")]
        conn.execute(
            """INSERT INTO agents_v2 (id, player_id, game, slot, kind, state, spins, recent_returns, updated_at)
               VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?)""",
            (r["id"], r["player_id"], r["game"], r["kind"], r["state"], r["spins"], json.dumps(returns), r["updated_at"]),
        )
    conn.execute("DROP TABLE agents")
    conn.execute("ALTER TABLE agents_v2 RENAME TO agents")

    conn.execute("ALTER TABLE curve_points ADD COLUMN agent_id INTEGER REFERENCES agents(id) ON DELETE CASCADE")
    conn.execute("""UPDATE curve_points SET agent_id =
                    (SELECT a.id FROM agents a WHERE a.player_id = curve_points.player_id AND a.slot = 0)""")
    conn.execute("CREATE INDEX idx_curve_agent ON curve_points (agent_id, spins)")


def _migrate_v3(conn: sqlite3.Connection) -> None:
    """Phase 3: each agent seat plays one game; agents rows become one learned memory per (seat, game)."""
    conn.execute("""
        CREATE TABLE seats (
            player_id INTEGER NOT NULL REFERENCES players(id) ON DELETE CASCADE,
            slot      INTEGER NOT NULL,
            game      TEXT    NOT NULL DEFAULT 'slots',   -- slots | blackjack | idle
            PRIMARY KEY (player_id, slot)
        )""")
    conn.execute("INSERT INTO seats (player_id, slot, game) SELECT player_id, slot, 'slots' FROM agents WHERE game = 'slots'")
    for column in (
        "stage2_seconds REAL",                         # active_seconds when Stage 2 was cleared
        "hands INTEGER NOT NULL DEFAULT 0",            # blackjack hands played (spins counts slots)
        "away_hands INTEGER NOT NULL DEFAULT 0",
    ):
        conn.execute(f"ALTER TABLE players ADD COLUMN {column}")


def _migrate_v4(conn: sqlite3.Connection) -> None:
    """One slots seat in Stage 2: a one-time notice for the player when an agent is moved off slots.
    (The move itself runs at startup, game.enforce_slots_limit_all, because it needs the game config.)"""
    conn.execute("ALTER TABLE players ADD COLUMN notice TEXT")


MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {
    2: _migrate_v2,
    3: _migrate_v3,
    4: _migrate_v4,
}
LATEST_VERSION = max(MIGRATIONS)


def connect(path: Path | str) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10, isolation_level=None)  # autocommit; explicit BEGIN for transactions
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 10000")
    return conn


def schema_version(conn: sqlite3.Connection) -> int:
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "schema_version" in tables:
        return int(conn.execute("SELECT version FROM schema_version").fetchone()[0])
    return 1 if "players" in tables else 0


def _backup(conn: sqlite3.Connection, path: Path, version: int) -> None:
    target = path.with_name(f"{path.name}.v{version}.bak")
    if target.exists():
        return
    dest = sqlite3.connect(target)
    try:
        conn.backup(dest)
    finally:
        dest.close()
    log.info("backed up schema v%d database to %s", version, target)


def migrate(conn: sqlite3.Connection, path: Path | None = None) -> int:
    """Bring the database to LATEST_VERSION. Returns the version it started at."""
    start = schema_version(conn)
    if start == 0:
        conn.executescript(SCHEMA_V1)
        version = 1
    else:
        version = start
        if version < LATEST_VERSION and path is not None:
            _backup(conn, path, version)
    if version > LATEST_VERSION:
        raise RuntimeError(f"Database schema v{version} is newer than this code (v{LATEST_VERSION}). Update the code.")
    conn.execute("PRAGMA foreign_keys = OFF")  # table rebuilds need this; can't be changed inside a transaction
    try:
        while version < LATEST_VERSION:
            nxt = version + 1
            conn.execute("BEGIN IMMEDIATE")
            try:
                MIGRATIONS[nxt](conn)
                conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
                conn.execute("DELETE FROM schema_version")
                conn.execute("INSERT INTO schema_version (version) VALUES (?)", (nxt,))
                bad = conn.execute("PRAGMA foreign_key_check").fetchall()
                if bad:
                    raise RuntimeError(f"migration to v{nxt} broke foreign keys: {[tuple(b) for b in bad][:5]}")
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            if start:
                log.info("migrated database schema v%d -> v%d", version, nxt)
            version = nxt
    finally:
        conn.execute("PRAGMA foreign_keys = ON")
    return start


def init_db(path: Path | str) -> int:
    """Create or upgrade the database. Returns the schema version it started at (0 = new)."""
    conn = connect(path)
    try:
        if str(path) != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL")
        return migrate(conn, Path(path) if str(path) != ":memory:" else None)
    finally:
        conn.close()
