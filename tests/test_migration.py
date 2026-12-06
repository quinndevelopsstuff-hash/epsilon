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
    assert db.schema_version(conn) == db.LATEST_VERSION == 2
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

    # Running it again changes nothing.
    assert db.init_db(path) == 2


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
