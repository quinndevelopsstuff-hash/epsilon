import json
import sqlite3

import pytest

from app import create_app, db
from app.auth import hash_password
from app.config import Settings

from .conftest import INVITE, login


def make_phase1_db(path):
    """A database exactly as Phase 1 left it: schema v1, two players with history."""
    conn = sqlite3.connect(path)
    conn.executescript(db.SCHEMA_V1)
    pw = hash_password("password123")
    conn.execute("""INSERT INTO players (id, username, username_lower, password_hash, bankroll_cents,
                    lifetime_profit_cents, spins, resets, recent_payouts) VALUES
                    (1, 'Alice', 'alice', ?, 64766, 54766, 5000, 0, '[0, 330, 0, 330]'),
                    (2, 'bob', 'bob', ?, 40, -19960, 2100, 1, '[0, 0]')""", (pw, pw))
    for pid, values in ((1, [0.88, 0.9, 0.92, 0.93, 1.15]), (2, [0.5, 0.2, 0.9, 0.1, 0.3])):
        state = {"n_arms": 5, "epsilon": 0.0821, "decay": 0.9995, "min_epsilon": 0.05,
                 "counts": [10, 20, 30, 40, 4900], "values": values}
        conn.execute("INSERT INTO agents (id, player_id, game, kind, state) VALUES (?, ?, 'slots', 'epsilon_greedy', ?)",
                     (pid * 10, pid, json.dumps(state)))
    conn.executemany("INSERT INTO curve_points (player_id, spins, rolling_return) VALUES (?, ?, ?)",
                     [(1, 100, 0.9), (1, 200, 1.1), (2, 100, 0.7)])
    conn.commit()
    conn.close()


def test_phase1_database_upgrades_in_place(tmp_path):
    path = tmp_path / "epsilon.db"
    make_phase1_db(path)
    before = sqlite3.connect(path).execute(
        "SELECT id, bankroll_cents, lifetime_profit_cents, spins, resets, password_hash FROM players ORDER BY id").fetchall()

    assert db.init_db(path) == 1
    conn = db.connect(path)
    assert db.schema_version(conn) == db.LATEST_VERSION == 4
    assert (tmp_path / "epsilon.db.v1.bak").exists()

    after = conn.execute(
        "SELECT id, bankroll_cents, lifetime_profit_cents, spins, resets, password_hash FROM players ORDER BY id").fetchall()
    assert [tuple(r) for r in after] == before
    p = conn.execute("SELECT * FROM players WHERE id = 1").fetchone()
    assert p["active_seconds"] == 0 and p["stage1_seconds"] is None and p["explore_floor"] is None

    agents = conn.execute("SELECT * FROM agents ORDER BY id").fetchall()
    assert [(a["id"], a["player_id"], a["slot"], a["spins"]) for a in agents] == [(10, 1, 0, 5000), (20, 2, 0, 2100)]
    assert json.loads(agents[0]["state"])["values"] == [0.88, 0.9, 0.92, 0.93, 1.15]
    assert json.loads(agents[0]["recent_returns"]) == [0, 3.3, 0, 3.3]
    assert [tuple(r) for r in conn.execute("SELECT agent_id, spins FROM curve_points ORDER BY id")] == \
        [(10, 100), (10, 200), (20, 100)]
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    # Phase 3: each agent gets a seat on slots.
    assert [tuple(r) for r in conn.execute("SELECT player_id, slot, game FROM seats ORDER BY player_id")] == \
        [(1, 0, "slots"), (2, 0, "slots")]

    # Running it again changes nothing.
    assert db.init_db(path) == 4


def test_migrated_accounts_keep_playing(tmp_path):
    path = tmp_path / "epsilon.db"
    make_phase1_db(path)
    app = create_app(Settings(secret_key="x" * 64, invite_code=INVITE, db_path=path), start_ticker=False,
                     test_config={"TESTING": True})
    client = app.test_client()
    assert login(client, username="alice").status_code == 302
    state = client.get("/api/state").get_json()
    assert state["bankroll"] == 647.66 and state["lifetime_profit"] == 547.66
    assert len(state["agents"]) == 1 and state["agents"][0]["curve"] == [[100, 0.9], [200, 1.1]]
    assert state["agents"][0]["machines"][4]["estimate"] == 1.15
    html = client.get("/leaderboard").get_data(as_text=True)
    assert html.index("Alice") < html.index("bob")
    # The migrated agent keeps learning through the Phase 2 tick.
    import numpy as np
    from app.game import tick
    conn = db.connect(path)
    tick(conn, app.config["GAME"], np.random.default_rng(0))
    assert conn.execute("SELECT spins FROM agents WHERE id = 10").fetchone()[0] == 5001


def make_phase2_db(path):
    """A database as Phase 2 left it: schema v2, a player with upgrades, two agents, curves and a Stage 1 clear."""
    make_phase1_db(path)
    conn = db.connect(path)
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("BEGIN")
    db.MIGRATIONS[2](conn)
    conn.execute("CREATE TABLE schema_version (version INTEGER NOT NULL)")
    conn.execute("INSERT INTO schema_version VALUES (2)")
    conn.execute("COMMIT")
    conn.execute("PRAGMA foreign_keys = ON")
    levels = {"power": 6, "cpu": 8, "bet": 8, "second_agent": 1, "exploration": 1}
    conn.executemany("INSERT INTO upgrades (player_id, name, level) VALUES (1, ?, ?)", levels.items())
    conn.execute("UPDATE players SET active_seconds = 2500, stage1_seconds = 2400, explore_floor = 0.01 WHERE id = 1")
    state = {"n_arms": 5, "epsilon": 0.05, "decay": 0.9995, "min_epsilon": 0.01,
             "counts": [1, 2, 3, 4, 900], "values": [0.9, 0.9, 0.9, 0.9, 1.2]}
    conn.execute("""INSERT INTO agents (id, player_id, game, slot, kind, state, spins, recent_returns)
                    VALUES (11, 1, 'slots', 1, 'epsilon_greedy', ?, 910, '[1.0, 2.0]')""", (json.dumps(state),))
    conn.execute("INSERT INTO curve_points (player_id, agent_id, spins, rolling_return) VALUES (1, 11, 900, 1.12)")
    conn.close()


def test_phase2_database_upgrades_to_v4_in_place(tmp_path):
    path = tmp_path / "epsilon.db"
    make_phase2_db(path)
    query = "SELECT id, bankroll_cents, lifetime_profit_cents, spins, active_seconds, stage1_seconds FROM players"
    before = [tuple(r) for r in sqlite3.connect(path).execute(query)]
    agents_before = [tuple(r) for r in sqlite3.connect(path).execute("SELECT * FROM agents ORDER BY id")]
    curves_before = [tuple(r) for r in sqlite3.connect(path).execute("SELECT * FROM curve_points ORDER BY id")]

    assert db.init_db(path) == 2
    assert (tmp_path / "epsilon.db.v2.bak").exists()
    backup = sqlite3.connect(tmp_path / "epsilon.db.v2.bak")
    assert backup.execute("SELECT version FROM schema_version").fetchone()[0] == 2
    conn = db.connect(path)
    assert db.schema_version(conn) == 4
    assert [tuple(r) for r in conn.execute(query)] == before
    assert [tuple(r) for r in conn.execute("SELECT * FROM agents ORDER BY id")] == agents_before
    assert [tuple(r) for r in conn.execute("SELECT * FROM curve_points ORDER BY id")] == curves_before
    assert {r["name"]: r["level"] for r in conn.execute("SELECT name, level FROM upgrades WHERE player_id = 1")} == \
        {"power": 6, "cpu": 8, "bet": 8, "second_agent": 1, "exploration": 1}
    assert [tuple(r) for r in conn.execute("SELECT player_id, slot, game FROM seats ORDER BY player_id, slot")] == \
        [(1, 0, "slots"), (1, 1, "slots"), (2, 0, "slots")]
    p = conn.execute("SELECT stage2_seconds, hands, away_hands FROM players WHERE id = 1").fetchone()
    assert tuple(p) == (None, 0, 0)
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []

    # The account plays on: both agents, Stage 2 shop open, leaderboard place kept.
    app = create_app(Settings(secret_key="x" * 64, invite_code=INVITE, db_path=path), start_ticker=False,
                     test_config={"TESTING": True})
    client = app.test_client()
    assert login(client, username="alice").status_code == 302
    state = client.get("/api/state").get_json()
    # At startup Stage 2 accounts keep one slots seat: agent 2 waits for the table, its memory kept
    assert state["stage1"]["cleared"] and [a["game"] for a in state["agents"]] == ["slots", "idle"]
    assert state["notice"] == ("Stage 2 is open: slots now have 1 seat, so Agent 2 moved to blackjack; "
                               "it waits until you buy the Blackjack table.")
    assert client.get("/api/state").get_json()["notice"] is None          # shown once
    assert [tuple(r) for r in conn.execute("SELECT * FROM agents ORDER BY id")] == agents_before
    assert [tuple(r) for r in conn.execute("SELECT player_id, slot, game FROM seats ORDER BY player_id, slot")] == \
        [(1, 0, "slots"), (1, 1, "idle"), (2, 0, "slots")]
    assert conn.execute("SELECT notice FROM players WHERE id = 2").fetchone()[0] is None   # Stage 1 player untouched
    assert [r["name"] for r in state["shop2"]][0] == "blackjack"
    html = client.get("/leaderboard?tab=stage1").get_data(as_text=True)
    assert "Alice" in html and "40:00" in html


def test_new_database_is_created_at_the_latest_version(tmp_path):
    path = tmp_path / "new.db"
    assert db.init_db(path) == 0
    conn = db.connect(path)
    assert db.schema_version(conn) == db.LATEST_VERSION
    assert not (tmp_path / "new.db.v1.bak").exists()


def test_newer_schema_is_refused(tmp_path):
    path = tmp_path / "future.db"
    db.init_db(path)
    db.connect(path).execute("UPDATE schema_version SET version = 99")
    with pytest.raises(RuntimeError, match="newer than this code"):
        db.init_db(path)
