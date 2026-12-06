import json

import numpy as np

from app import db
from app.config import load_game_config
from app.game import Ticker, play, reset_bankroll, tick, new_agent

from .conftest import signup

CFG = load_game_config()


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
    # It can only keep going while the bankroll is >= $1.
    assert 1 <= result.spins <= 10
    assert 250 + result.profit_cents < 100 or result.spins == 10


def test_tick_plays_ten_spins_and_writes_state(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    assert tick(conn, CFG, np.random.default_rng(0)) == 1
    p = conn.execute("SELECT * FROM players").fetchone()
    assert p["spins"] == 10
    assert p["bankroll_cents"] == 10000 + p["lifetime_profit_cents"]
    assert len(json.loads(p["recent_payouts"])) == 10
    state = json.loads(conn.execute("SELECT state FROM agents").fetchone()["state"])
    assert sum(state["counts"]) == 10
    assert conn.execute("SELECT COUNT(*) FROM curve_points").fetchone()[0] == 1


def test_broke_player_stops_and_can_reset(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    conn.execute("UPDATE players SET bankroll_cents = 50")
    assert tick(conn, CFG, np.random.default_rng(0)) == 0
    assert conn.execute("SELECT spins FROM players").fetchone()[0] == 0

    state = client.get("/api/state").get_json()
    assert state["active"] is False

    html = client.get("/").get_data(as_text=True)
    token = html.split('name="csrf-token" content="')[1].split('"')[0]
    r = client.post("/api/reset", headers={"X-CSRF-Token": token})
    assert r.status_code == 200
    body = r.get_json()
    assert body["bankroll"] == 100 and body["resets"] == 1 and body["active"] is True
    # A second reset isn't allowed while the bankroll covers a bet.
    assert client.post("/api/reset", headers={"X-CSRF-Token": token}).status_code == 409


def test_reset_requires_csrf(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    conn.execute("UPDATE players SET bankroll_cents = 0")
    assert client.post("/api/reset").status_code == 400
    assert reset_bankroll(conn, 1, CFG) is True


def test_curve_is_bounded(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    rng = np.random.default_rng(3)
    for _ in range(800):
        conn.execute("UPDATE players SET bankroll_cents = 10000")
        tick(conn, CFG, rng)
    n = conn.execute("SELECT COUNT(*) FROM curve_points").fetchone()[0]
    assert 0 < n <= CFG.curve_max_points
    spins = [r[0] for r in conn.execute("SELECT spins FROM curve_points ORDER BY spins")]
    assert spins[-1] == 8000


def test_ticker_thread_runs_and_health(app, client, tmp_path):
    ticker = Ticker(app.config["DB_PATH"], CFG, game_speed=20.0, seed=0)
    app.extensions["ticker"] = ticker
    signup(client)
    ticker.start()
    try:
        import time
        deadline = time.time() + 5
        while time.time() < deadline and client.get("/api/state").get_json()["spins"] < 30:
            time.sleep(0.05)
        assert client.get("/api/state").get_json()["spins"] >= 30
        assert client.get("/health").status_code == 200
    finally:
        ticker.stop()
    assert client.get("/health").status_code == 503
