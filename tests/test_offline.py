import json

import numpy as np

from app import db, game
from app.config import load_game_config
from app.game import Presence, catch_up, tick

from .conftest import logout, signup

CFG = load_game_config()
ECON = CFG.econ
EIGHT_HOURS = 8 * 3600


def two_players(app, client):
    signup(client, username="online")
    logout(client)
    signup(client, username="away")
    conn = db.connect(app.config["DB_PATH"])
    conn.execute("UPDATE players SET bankroll_cents = 10000000")
    conn.execute("INSERT INTO upgrades (player_id, name, level) VALUES (1, 'cpu', 4), (2, 'cpu', 4)")  # 3 spins/tick
    return conn


def test_away_players_play_at_half_speed(app, client):
    conn = two_players(app, client)
    rng = np.random.default_rng(0)
    for _ in range(101):
        tick(conn, CFG, rng, is_active=lambda pid: pid == 1)
    online, away = conn.execute("SELECT * FROM players ORDER BY id").fetchall()
    assert online["spins"] == 303          # 3 spins x 101 ticks
    assert away["spins"] == 151            # 1.5 per tick on average: floor(151.5)
    assert abs(conn.execute("SELECT spin_credit FROM agents WHERE player_id = 2").fetchone()[0] - 0.5) < 1e-9
    assert abs(online["active_seconds"] - 101 * ECON.tick_seconds) < 1e-6 and online["away_seconds"] == 0
    assert away["active_seconds"] == 0 and abs(away["away_seconds"] - 101 * ECON.tick_seconds) < 1e-6
    assert away["away_spins"] == 151 and away["away_profit_cents"] == away["lifetime_profit_cents"]
    # Away spins are real spins: the agent keeps learning.
    assert sum(json.loads(conn.execute("SELECT state FROM agents WHERE player_id = 2").fetchone()[0])["counts"]) == 151


def test_presence_window():
    now = [1000.0]
    presence = Presence(120, clock=lambda: now[0])
    assert not presence.is_active(1)
    presence.seen(1)
    now[0] += 119
    assert presence.is_active(1)
    now[0] += 2
    assert not presence.is_active(1)


def test_requests_mark_a_player_active(app, client):
    signup(client)
    assert not app.extensions["presence"].is_active(1)  # the signup POST ran before the session existed
    client.get("/leaderboard")
    assert app.extensions["presence"].is_active(1)


def _set_agent_preference(conn, player_id, machine_index):
    row = conn.execute("SELECT id, state FROM agents WHERE player_id = ?", (player_id,)).fetchone()
    state = json.loads(row["state"])
    state["values"] = [0.5] * 5
    state["values"][machine_index] = 1.2
    conn.execute("UPDATE agents SET state = ? WHERE id = ?", (json.dumps(state), row["id"]))
    return state


def test_catch_up_is_capped_at_8_hours_and_uses_expected_value(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    state = _set_agent_preference(conn, 1, 4)  # prefers machine 5 (true return 1.155)
    now = 1_000_000.0
    conn.execute("UPDATE players SET last_tick_at = ?", (now - 3 * 24 * 3600,))  # down for 3 days
    assert catch_up(conn, CFG, now=now) == 1
    p = conn.execute("SELECT * FROM players").fetchone()
    spins = int(EIGHT_HOURS * ECON.ticks_per_second * ECON.base_spins_per_tick * ECON.away_speed)
    profit = round(spins * 100 * (CFG.machines[4].expected_return - 1))
    assert p["away_seconds"] == EIGHT_HOURS
    assert p["spins"] == p["away_spins"] == spins
    assert p["bankroll_cents"] == 10000 + profit and p["away_profit_cents"] == profit
    assert p["last_tick_at"] == now
    # The agent does not learn during catch-up.
    assert json.loads(conn.execute("SELECT state FROM agents").fetchone()[0]) == state


def test_catch_up_never_makes_cash_negative(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    _set_agent_preference(conn, 1, 0)  # prefers machine 1 (true return 0.88): a big expected loss
    now = 1_000_000.0
    conn.execute("UPDATE players SET last_tick_at = ?", (now - 6 * 3600,))
    catch_up(conn, CFG, now=now)
    p = conn.execute("SELECT * FROM players").fetchone()
    assert p["bankroll_cents"] == 0
    assert p["lifetime_profit_cents"] == -10000 and p["away_profit_cents"] == -10000


def test_catch_up_with_two_agents_and_bigger_bets(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    game.create_player_agent(conn, 1, CFG, slot=1)
    conn.execute("INSERT INTO upgrades (player_id, name, level) VALUES (1, 'bet', 4), (1, 'cpu', 2), (1, 'power', 3), (1, 'second_agent', 1)")
    for slot in (0, 1):
        row = conn.execute("SELECT id, state FROM agents WHERE slot = ?", (slot,)).fetchone()
        st = json.loads(row["state"])
        st["values"] = [0, 0, 0, 0, 1.0]
        conn.execute("UPDATE agents SET state = ? WHERE id = ?", (json.dumps(st), row["id"]))
    now = 5_000_000.0
    conn.execute("UPDATE players SET last_tick_at = ?", (now - 3600,))
    catch_up(conn, CFG, now=now)
    p = conn.execute("SELECT * FROM players").fetchone()
    per_agent = int(3600 * ECON.ticks_per_second * (ECON.base_spins_per_tick + 2 * ECON.spins_per_cpu_level) * 0.5)
    assert p["spins"] == 2 * per_agent
    assert p["bankroll_cents"] == 10000 + 2 * round(per_agent * 200 * (CFG.machines[4].expected_return - 1))


def test_broke_player_gets_no_catch_up(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    conn.execute("UPDATE players SET bankroll_cents = 40, last_tick_at = ?", (1000.0,))
    catch_up(conn, CFG, now=5000.0)
    p = conn.execute("SELECT * FROM players").fetchone()
    assert p["bankroll_cents"] == 40 and p["spins"] == 0


def test_welcome_back_shows_once(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    _set_agent_preference(conn, 1, 4)
    now = 2_000_000.0
    conn.execute("UPDATE players SET last_tick_at = ?", (now - 2 * 3600,))
    catch_up(conn, CFG, now=now)
    p = conn.execute("SELECT away_spins, away_profit_cents FROM players").fetchone()
    welcome = client.get("/api/state").get_json()["welcome"]
    assert welcome == {"seconds": 7200.0, "spins": p["away_spins"], "hands": 0, "profit": p["away_profit_cents"] / 100}
    assert client.get("/api/state").get_json()["welcome"] is None


def test_short_absences_are_not_announced(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    rng = np.random.default_rng(0)
    for _ in range(10):  # about 11 seconds away
        tick(conn, CFG, rng, is_active=lambda pid: False)
    assert client.get("/api/state").get_json()["welcome"] is None
    assert conn.execute("SELECT away_seconds FROM players").fetchone()[0] == 0
