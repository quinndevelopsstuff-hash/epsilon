import contextlib
import threading

import numpy as np
import pytest

from app import db, game, shop
from app.config import load_game_config
from app.shop import PurchaseError, buy, check_purchase, cost_dollars, total_cost_dollars

from .conftest import csrf_from, signup

CFG = load_game_config()
ECON = CFG.econ


def set_cash(conn, cents, player_id=1):
    conn.execute("UPDATE players SET bankroll_cents = ? WHERE id = ?", (cents, player_id))


def set_levels(conn, player_id=1, **levels):
    for name, level in levels.items():
        conn.execute("""INSERT INTO upgrades (player_id, name, level) VALUES (?, ?, ?)
                        ON CONFLICT (player_id, name) DO UPDATE SET level = excluded.level""", (player_id, name, level))


def post_buy(client, name):
    return client.post("/api/buy", json={"upgrade": name}, headers={"X-CSRF-Token": csrf_from(client, "/")})


# ---- costs ------------------------------------------------------------------------------------

EXPECTED_COSTS = {
    "power": [40, 46, 53, 61, 70, 80],
    "cpu": [50, 57, 66, 76, 87, 101, 116, 133],
    "bet": [60, 69, 79, 91, 105, 121, 139, 160],
    "second_agent": [90],
    "exploration": [50],
}


def test_every_cost_follows_the_formula():
    assert {u.name for u in ECON.upgrades} == set(EXPECTED_COSTS)
    assert ECON.cost_growth == 1.15
    for u in ECON.upgrades:
        costs = [cost_dollars(ECON, u.name, n) for n in range(u.max_level)]
        assert costs == [round(u.base_cost * 1.15 ** n) for n in range(u.max_level)]
        assert costs == EXPECTED_COSTS[u.name]
        assert cost_dollars(ECON, u.name, u.max_level) is None
    assert {u.name: (u.max_level, u.base_cost) for u in ECON.upgrades} == {
        "power": (6, 40), "cpu": (8, 50), "bet": (8, 60), "second_agent": (1, 90), "exploration": (1, 50)}


def test_reserve_and_tick_rate():
    assert ECON.reserve_bets == 50
    assert ECON.ticks_per_second == 1.15


def test_total_to_max_is_about_2000():
    assert abs(total_cost_dollars(ECON) - 2000) <= 5


def test_effects():
    assert shop.bet_cents(ECON, {}) == 100 and shop.bet_cents(ECON, {"bet": 8}) == 300
    assert shop.spins_per_tick(ECON, {}) == ECON.base_spins_per_tick
    assert shop.spins_per_tick(ECON, {"cpu": 8}) == ECON.base_spins_per_tick + 8 * ECON.spins_per_cpu_level
    assert shop.agent_count({}) == 1 and shop.agent_count({"second_agent": 1}) == 2


# ---- refusals -------------------------------------------------------------------------------

@pytest.mark.parametrize("levels, cash, name, reason, message", [
    ({}, 3000, "power", "cash", "Not enough cash"),
    ({}, 8900, "power", "reserve", "Reserve rule: keep $50 (50 bets)"),            # 89 - 40 = 49 < 50
    ({"bet": 4}, 13900, "power", "reserve", "Reserve rule: keep $100 (50 bets)"),  # bet $2: 139 - 40 = 99 < 100
    ({"cpu": 2}, 10**6, "cpu", "requires", "Needs Power 1"),
    ({"cpu": 4, "power": 2}, 10**6, "cpu", "requires", "Needs Power 3"),
    ({"power": 2}, 10**6, "second_agent", "requires", "Needs Power 3"),
    ({"power": 6}, 10**6, "power", "maxed", "Maxed"),
    ({"second_agent": 1, "power": 3}, 10**6, "second_agent", "maxed", "Maxed"),
    ({"exploration": 1}, 10**6, "exploration", "maxed", "Maxed"),
])
def test_refusal_reasons(levels, cash, name, reason, message):
    check = check_purchase(ECON, levels, cash, name)
    assert not check.ok and check.reason == reason and check.message == message


def test_allowed_purchases():
    assert check_purchase(ECON, {}, 9000, "power").ok              # 90 - 40 = 50 = reserve
    assert check_purchase(ECON, {"bet": 4}, 14000, "power").ok     # bet $2: 140 - 40 = 100 = reserve
    assert check_purchase(ECON, {"cpu": 2, "power": 1}, 10**6, "cpu").ok
    assert check_purchase(ECON, {"power": 3}, 10**6, "second_agent").ok


def test_buy_through_the_api(app, client):
    signup(client)
    r = post_buy(client, "cpu")
    assert r.status_code == 200
    state = r.get_json()
    assert state["bankroll"] == 50.0
    cpu = next(row for row in state["shop"] if row["name"] == "cpu")
    assert cpu["level"] == 1 and cpu["next_cost"] == 57
    # $50 left: the next CPU ($57) is refused for cash, Power ($40) by the reserve rule.
    r = post_buy(client, "cpu")
    assert r.status_code == 409 and r.get_json()["reason"] == "cash"
    r = post_buy(client, "power")
    assert r.status_code == 409 and r.get_json()["reason"] == "reserve"
    assert client.get("/api/state").get_json()["bankroll"] == 50.0


def test_api_refusals_and_validation(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    set_cash(conn, 10**6)
    set_levels(conn, cpu=2, power=6)
    assert post_buy(client, "power").get_json()["reason"] == "maxed"
    set_levels(conn, power=0)
    r = post_buy(client, "cpu")
    assert r.status_code == 409 and r.get_json() == {"error": "Needs Power 1", "reason": "requires"}
    assert post_buy(client, "second_agent").get_json()["error"] == "Needs Power 3"
    assert post_buy(client, "nonsense").status_code == 400
    assert client.post("/api/buy", json={"upgrade": "power"}).status_code == 400  # no CSRF token


def test_shop_rows_say_why_a_button_is_disabled(app, client):
    signup(client)
    rows = {r["name"]: r for r in client.get("/api/state").get_json()["shop"]}
    assert rows["cpu"]["can_buy"] and rows["cpu"]["next_cost"] == 50
    assert rows["power"]["can_buy"]
    assert not rows["second_agent"]["can_buy"] and rows["second_agent"]["message"] == "Needs Power 3"
    assert rows["cpu"]["can_buy"]                                # $100 - $50 leaves $50: exactly the reserve
    assert not rows["bet"]["can_buy"] and rows["bet"]["reason"] == "reserve"  # $100 - $60 leaves $40 < $50


def test_second_agent_plays_in_parallel(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    set_cash(conn, 100000)
    set_levels(conn, power=3)
    assert post_buy(client, "second_agent").status_code == 200
    state = client.get("/api/state").get_json()
    assert [a["name"] for a in state["agents"]] == ["Agent 1", "Agent 2"]
    rng = np.random.default_rng(0)
    for _ in range(100):
        game.tick(conn, CFG, rng)
    agents = conn.execute("SELECT slot, spins, state FROM agents ORDER BY slot").fetchall()
    assert [a["spins"] for a in agents] == [100, 100]
    assert agents[0]["state"] != agents[1]["state"]  # each learns on its own
    state = client.get("/api/state").get_json()
    assert state["spins"] == 200 and all(len(a["curve"]) == 1 for a in state["agents"])


def test_exploration_slider(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    token = csrf_from(client, "/")
    explore = lambda body, tok=token: client.post("/api/explore", json=body, headers={"X-CSRF-Token": tok})
    assert explore({"floor": 0.2}).status_code == 409   # not bought yet
    set_cash(conn, 100000)
    assert post_buy(client, "exploration").status_code == 200
    assert client.get("/api/state").get_json()["explore"] == {"unlocked": True, "floor": 0.05, "min": 0.01, "max": 0.3}
    for bad in ({"floor": 0.5}, {"floor": 0.0}, {"floor": "x"}, {"floor": True}, {}):
        assert explore(bad).status_code == 400
    assert client.post("/api/explore", json={"floor": 0.2}).status_code == 400  # no CSRF token
    r = explore({"floor": 0.2})
    assert r.status_code == 200 and r.get_json()["explore"]["floor"] == 0.2
    # The agent keeps learning, with the new floor.
    rng = np.random.default_rng(0)
    for _ in range(5):
        game.tick(conn, CFG, rng)
    _, p = game.load_players(conn, CFG)[0]
    assert p.agents[0].agent.min_epsilon == 0.2 and p.agents[0].agent.epsilon >= 0.2
    assert p.agents[0].spins == 5


def test_upgrades_survive_a_reset(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    post_buy(client, "cpu")
    set_cash(conn, 0)
    assert game.reset_bankroll(conn, 1, CFG)
    assert shop.load_levels(conn, 1) == {"cpu": 1}


def test_clearing_stage_1(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    set_levels(conn, power=6, cpu=8, bet=7, second_agent=1, exploration=1)
    conn.execute("UPDATE players SET bankroll_cents = 100000, active_seconds = 2468.4")
    assert client.get("/api/state").get_json()["stage1"] == {"cleared": False, "seconds": None}
    assert post_buy(client, "bet").status_code == 200
    state = client.get("/api/state").get_json()
    assert state["stage1"] == {"cleared": True, "seconds": 2468.4}
    assert all(not r["can_buy"] and r["reason"] == "maxed" for r in state["shop"])
    html = client.get("/").get_data(as_text=True)
    assert "Stage 2 is open" in html
    assert state["shop2"] and state["shop2"][0]["name"] == "blackjack" and state["shop2"][0]["can_buy"]


def test_two_purchases_at_once_cannot_spend_the_same_cash(app, client, monkeypatch):
    """Two buys race for $90 that only covers one; the transaction alone must prevent a double spend."""
    signup(client)
    path = app.config["DB_PATH"]
    conn = db.connect(path)
    # $120: CPU ($50) or Bet ($60) alone leaves at least the $50 reserve; both together can't fit.
    set_levels(conn, power=1)
    # Take the in-process lock out of the picture: SQLite's BEGIN IMMEDIATE must be enough on its own.
    monkeypatch.setattr(game, "game_lock", contextlib.nullcontext())
    for attempt in range(10):
        set_cash(conn, 12000)
        conn.execute("DELETE FROM upgrades WHERE name IN ('cpu', 'bet')")
        barrier = threading.Barrier(2)
        results = []

        def worker(name):
            c = db.connect(path)
            barrier.wait()
            try:
                buy(c, 1, name, CFG)
                results.append("ok")
            except PurchaseError as e:
                results.append(e.check.reason)
            finally:
                c.close()

        threads = [threading.Thread(target=worker, args=(n,)) for n in ("cpu", "bet")]  # $50 and $60
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sorted(results) in (["cash", "ok"], ["ok", "reserve"]), results
        cash = conn.execute("SELECT bankroll_cents FROM players").fetchone()[0]
        bought = shop.load_levels(conn, 1)
        spent = 5000 * bought.get("cpu", 0) + 6000 * bought.get("bet", 0)
        assert cash == 12000 - spent and cash >= 0 and spent in (5000, 6000)


def test_concurrent_api_buys(app, client):
    """The same race through the HTTP API with two browser sessions of one player."""
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    set_cash(conn, 12000)
    set_levels(conn, power=1)
    from .conftest import login
    other = app.test_client()
    login(other)
    clients = [(client, csrf_from(client, "/")), (other, csrf_from(other, "/"))]
    barrier = threading.Barrier(2)
    codes = []

    def worker(c, tok, name):
        barrier.wait()
        codes.append(c.post("/api/buy", json={"upgrade": name}, headers={"X-CSRF-Token": tok}).status_code)

    threads = [threading.Thread(target=worker, args=(c, t, n)) for (c, t), n in zip(clients, ("cpu", "bet"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(codes) == [200, 409]
    cash = conn.execute("SELECT bankroll_cents FROM players").fetchone()[0]
    assert cash in (7000, 6000)
