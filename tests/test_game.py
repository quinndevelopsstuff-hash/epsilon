import json
import time
from dataclasses import replace

import numpy as np

from app import db
from app.config import load_game_config
from app.game import Ticker, new_agent, play, reset_bankroll, tick

from .conftest import csrf_from, signup

CFG = load_game_config()
DT = CFG.econ.tick_seconds


def _sd(m):
    return m.payout * (m.win_chance * (1 - m.win_chance)) ** 0.5


def test_machine_rules():
    """Machine 5 is the only machine that returns more than $1 per $1; the others return 0.85-0.97.
    Machine 5 also has the biggest swings, but far less extreme than Phase 1's original 8% x 13.0 (sd 3.53)."""
    *others, five = CFG.machines
    assert five.win_chance * five.payout > 1.0
    for m in others:
        assert 0.85 <= m.win_chance * m.payout <= 0.97, m
    assert all(_sd(five) > _sd(m) for m in others)
    assert _sd(five) < 2.5


def test_play_stops_when_bankroll_cannot_cover_a_bet():
    rng = np.random.default_rng(0)
    result = play(new_agent(CFG, rng), CFG, bankroll_cents=250, n_spins=10, rng=rng)
    assert 1 <= result.spins <= 10
    assert 250 + result.profit_cents < 100 or result.spins == 10


def test_play_with_a_bigger_bet():
    rng = np.random.default_rng(5)
    result = play(new_agent(CFG, rng), CFG, bankroll_cents=100000, n_spins=200, rng=rng, bet=300)
    assert result.wagered_cents == 200 * 300
    assert all(p == 0 or p == round(CFG.machines[m].payout * 300) for p, m in zip(result.payouts, result.machines))


def test_tick_writes_state(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    assert tick(conn, CFG, np.random.default_rng(0)) == 1
    p = conn.execute("SELECT * FROM players").fetchone()
    a = conn.execute("SELECT * FROM agents").fetchone()
    assert p["spins"] == a["spins"] == 1  # 1 spin per tick at CPU 0
    assert p["bankroll_cents"] == 10000 + p["lifetime_profit_cents"]
    assert abs(p["active_seconds"] - DT) < 1e-9 and p["away_seconds"] == 0
    assert p["last_tick_at"] is not None
    assert len(json.loads(a["recent_returns"])) == 1
    assert sum(json.loads(a["state"])["counts"]) == 1
    assert conn.execute("SELECT COUNT(*) FROM curve_points").fetchone()[0] == 0  # first point at 100 spins
    for _ in range(99):
        tick(conn, CFG, np.random.default_rng(1))
    assert [tuple(r) for r in conn.execute("SELECT agent_id, spins FROM curve_points")] == [(a["id"], 100)]


def test_curve_is_bounded(app, client):
    signup(client)
    cfg = replace(CFG, curve_max_points=20)
    conn = db.connect(app.config["DB_PATH"])
    conn.execute("INSERT INTO upgrades (player_id, name, level) VALUES (1, 'cpu', 8)")  # 5 spins per tick
    rng = np.random.default_rng(3)
    for _ in range(1000):
        conn.execute("UPDATE players SET bankroll_cents = 10000")
        tick(conn, cfg, rng)
    n = conn.execute("SELECT COUNT(*) FROM curve_points").fetchone()[0]
    assert 0 < n <= cfg.curve_max_points
    assert conn.execute("SELECT MAX(spins) FROM curve_points").fetchone()[0] == 5000


def test_broke_player_stops_and_can_reset(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    conn.execute("UPDATE players SET bankroll_cents = 50")
    assert tick(conn, CFG, np.random.default_rng(0)) == 0
    assert conn.execute("SELECT spins FROM players").fetchone()[0] == 0
    assert client.get("/api/state").get_json()["active"] is False

    token = csrf_from(client, "/")
    r = client.post("/api/reset", headers={"X-CSRF-Token": token})
    assert r.status_code == 200
    body = r.get_json()
    assert body["bankroll"] == 100 and body["resets"] == 1 and body["active"] is True
    assert client.post("/api/reset", headers={"X-CSRF-Token": token}).status_code == 409


def test_reset_uses_the_current_bet(app, client):
    """With Bet size 8 ($3 bets), $2.50 can't cover a bet, so Reset is allowed."""
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    conn.execute("INSERT INTO upgrades (player_id, name, level) VALUES (1, 'bet', 8)")
    conn.execute("UPDATE players SET bankroll_cents = 250")
    assert reset_bankroll(conn, 1, CFG) is True


def test_reset_requires_csrf(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    conn.execute("UPDATE players SET bankroll_cents = 0")
    assert client.post("/api/reset").status_code == 400
    assert reset_bankroll(conn, 1, CFG) is True


def test_ticker_thread_runs_and_health(app, client):
    ticker = Ticker(app.config["DB_PATH"], CFG, game_speed=20.0, seed=0, presence=app.extensions["presence"])
    app.extensions["ticker"] = ticker
    signup(client)
    ticker.start()
    try:
        deadline = time.time() + 8
        while time.time() < deadline and client.get("/api/state").get_json()["spins"] < 30:
            time.sleep(0.05)
        state = client.get("/api/state").get_json()
        assert state["spins"] >= 30
        assert state["active_seconds"] > 0  # polling keeps the player active
        assert client.get("/health").status_code == 200
    finally:
        ticker.stop()
    assert client.get("/health").status_code == 503
