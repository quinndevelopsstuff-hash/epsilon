"""Stage 2: shop, slots limits, game assignment, separate memories, Retrain and the Stage 2 clear."""
import json

import numpy as np
import pytest

from app import db
from app.blackjack import load_pretrained
from app.config import load_game_config
from app.game import MemoryCache, load_players, tick
from app.shop import (bet_cents, bj_unit_cents, check_assign, check_purchase, cost_dollars, reserve_unit_cents,
                      stage2_cleared, total_cost_dollars)

from .conftest import csrf_from, signup
from .test_shop import post_buy, set_levels

CFG = load_game_config()
ECON = CFG.econ
STAGE1_MAX = {u.name: u.max_level for u in ECON.upgrades}

# Written out by hand from the brief: level n+1 costs round(base * 1.15^n).
EXPECTED_STAGE2 = {
    "blackjack": [400],
    "power2": [400, 460, 529, 608, 700, 805],
    "ram": [300, 345, 397, 456, 525, 603, 694, 798],
    "gpu": [350, 402, 463, 532, 612, 704, 810, 931],
    "farm": [500, 575, 661, 760],
    "bet2": [450, 518, 595, 684, 787, 905],
    "retrain": [740],
}


def test_every_stage2_price_level():
    assert [u.name for u in ECON.stage2_upgrades] == list(EXPECTED_STAGE2)
    for name, prices in EXPECTED_STAGE2.items():
        u = ECON.upgrade(name)
        assert u.max_level == len(prices)
        assert [cost_dollars(ECON, name, n) for n in range(u.max_level)] == prices, name
        assert cost_dollars(ECON, name, u.max_level) is None


def test_stage2_total_is_about_20000():
    total = total_cost_dollars(ECON, stage=2)
    assert total == sum(sum(p) for p in EXPECTED_STAGE2.values()) == 19_999
    assert abs(total - 20_000) <= 50
    assert total_cost_dollars(ECON, stage=1) == 2_000  # Stage 1 unchanged


def test_fixed_stage2_values():
    assert ECON.cost_growth == 1.15 and ECON.reserve_bets == 50 and ECON.ticks_per_second == 1.15
    assert ECON.slots_seats == 1 and ECON.slots_max_bet_cents == 300     # 1 seat: owner decision
    assert 25 <= ECON.bet2_step_cents <= 100 and ECON.bet2_base_cents == 300


def test_slots_bet_is_capped_and_bet2_raises_only_the_blackjack_unit():
    maxed = {**STAGE1_MAX, "bet2": 6}
    assert bet_cents(ECON, maxed) == 300
    assert bj_unit_cents(ECON, maxed) == 300 + 6 * ECON.bet2_step_cents
    assert bj_unit_cents(ECON, STAGE1_MAX) == 300
    # The reserve is 50 bets: of the slots bet in Stage 1, of the blackjack unit in Stage 2.
    assert reserve_unit_cents(ECON, {"bet": 4}) == 200
    assert reserve_unit_cents(ECON, maxed) == bj_unit_cents(ECON, maxed)


S1 = STAGE1_MAX
RICH = 10**9


@pytest.mark.parametrize("levels,cash,name,reason,message", [
    ({}, RICH, "blackjack", "requires", "Clear Stage 1 first"),
    ({**S1, "power": 5}, RICH, "power2", "requires", "Clear Stage 1 first"),
    (S1, RICH, "ram", "requires", "Needs Blackjack table"),
    (S1, RICH, "gpu", "requires", "Needs Blackjack table"),
    ({**S1, "blackjack": 1, "gpu": 2}, RICH, "gpu", "gpu_cap", "GPU cap: needs Power II 1"),
    ({**S1, "blackjack": 1, "gpu": 5, "power2": 2}, RICH, "gpu", "gpu_cap", "GPU cap: needs Power II 4"),
    (S1, RICH, "farm", "farm_cap", "Farm cap: needs Power II 1"),
    ({**S1, "power2": 2, "farm": 2}, RICH, "farm", "farm_cap", "Farm cap: needs Power II 3"),
    ({**S1, "blackjack": 1}, RICH, "blackjack", "maxed", "Maxed"),
    ({**S1, "retrain": 1}, RICH, "retrain", "maxed", "Maxed"),
    (S1, 39_999, "blackjack", "cash", "Not enough cash"),
    (S1, 40_000 + 14_999, "blackjack", "reserve", "Reserve rule: keep $150 (50 bets)"),
    ({**S1, "bet2": 6}, 73_999, "retrain", "cash", "Not enough cash"),
    ({**S1, "bet2": 6}, 74_000 + 50 * (300 + 6 * ECON.bet2_step_cents) - 1, "retrain", "reserve",
     f"Reserve rule: keep ${50 * (300 + 6 * ECON.bet2_step_cents) // 100} (50 bets)"),
])
def test_stage2_refusal_reasons(levels, cash, name, reason, message):
    check = check_purchase(ECON, levels, cash, name)
    assert not check.ok and (check.reason, check.message) == (reason, message)


def test_stage2_allowed_purchases():
    assert check_purchase(ECON, S1, 40_000 + 15_000, "blackjack").ok
    assert check_purchase(ECON, {**S1, "blackjack": 1, "gpu": 2, "power2": 1}, RICH, "gpu").ok
    assert check_purchase(ECON, {**S1, "power2": 1}, RICH, "farm").ok
    assert check_purchase(ECON, S1, RICH, "bet2").ok
    full = {**S1, **{n: len(p) for n, p in EXPECTED_STAGE2.items()}}
    assert stage2_cleared(ECON, full) and not stage2_cleared(ECON, {**full, "gpu": 7})


def test_slots_are_full_after_one_agent():
    seats = {0: "slots", 1: "blackjack", 2: "blackjack"}
    levels = {**S1, "blackjack": 1, "power2": 1, "farm": 1}
    check = check_assign(ECON, levels, seats, 2, "slots")
    assert not check.ok and check.reason == "slots_full" and check.message == "Slots are full (1 seat)"
    assert check_assign(ECON, levels, {0: "blackjack", 1: "blackjack", 2: "blackjack"}, 2, "slots").ok
    assert check_assign(ECON, levels, seats, 0, "blackjack").ok
    check = check_assign(ECON, S1, {0: "slots", 1: "idle"}, 0, "blackjack")
    assert (check.reason, check.message) == ("requires", "Buy the Blackjack table first")
    assert check_assign(ECON, levels, seats, 7, "slots").reason == "unknown"
    assert check_assign(ECON, levels, seats, 0, "poker").reason == "unknown"


# ---- through the API ---------------------------------------------------------------------------

def stage2_player(app, client, cash_cents=10_000_000, **levels):
    """A player who has cleared Stage 1 (two agents) plus the given Stage 2 levels. As in the game, the
    second agent left slots when Stage 2 opened: it plays blackjack, or waits for the table."""
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    from app.game import create_player_agent, enforce_slots_limit, take_notice
    create_player_agent(conn, 1, app.config["GAME"], slot=1)
    set_levels(conn, **{**S1, **levels})
    conn.execute("UPDATE players SET bankroll_cents = ?, stage1_seconds = 2400, active_seconds = 2400 WHERE id = 1",
                 (cash_cents,))
    enforce_slots_limit(conn, 1, app.config["GAME"], {**S1, **levels})
    take_notice(conn, 1)
    return conn


def post(client, url, body):
    return client.post(url, json=body, headers={"X-CSRF-Token": csrf_from(client, "/")})


def seats(conn):
    return {r["slot"]: r["game"] for r in conn.execute("SELECT slot, game FROM seats WHERE player_id = 1")}


def test_stage2_shop_opens_after_stage_1(app, client):
    signup(client)
    state = client.get("/api/state").get_json()
    assert state["shop2"] == [] and not state["stage1"]["cleared"]
    assert post_buy(client, "blackjack").get_json()["reason"] == "requires"


def test_clearing_stage_1_moves_the_second_slots_agent_with_a_notice(app, client):
    signup(client)
    conn = db.connect(app.config["DB_PATH"])
    from app.game import create_player_agent
    create_player_agent(conn, 1, app.config["GAME"], slot=1)
    last = next(n for n, lvl in S1.items() if lvl > 1)
    set_levels(conn, **{**S1, last: S1[last] - 1})
    conn.execute("UPDATE players SET bankroll_cents = ?, active_seconds = 2000 WHERE id = 1", (RICH,))
    conn.execute("UPDATE seats SET game = 'slots' WHERE player_id = 1")
    assert seats(conn) == {0: "slots", 1: "slots"}                    # two slots seats in Stage 1
    assert client.get("/api/state").get_json()["notice"] is None
    r = post_buy(client, last)                                         # the last Stage 1 upgrade
    assert r.status_code == 200
    assert seats(conn) == {0: "slots", 1: "idle"}                      # no table yet: waits
    state = r.get_json()                                               # the page shows it from this reply
    assert state["stage1"]["cleared"] and state["agents"][1]["game"] == "idle"
    assert state["notice"].startswith("Stage 2 is open: slots now have 1 seat, so Agent 2 moved to blackjack")
    assert client.get("/api/state").get_json()["notice"] is None       # shown once, then cleared
    r = post(client, "/api/assign", {"slot": 1, "game": "slots"})
    assert r.status_code == 409 and r.get_json()["reason"] == "slots_full"
    assert memory(conn, 1, "slots") is not None                       # its slots memory is kept


def test_startup_moves_extra_slots_agents_to_an_owned_table(app, client):
    conn = stage2_player(app, client, blackjack=1)
    conn.execute("UPDATE seats SET game = 'slots' WHERE player_id = 1")    # as saved by an older version
    from app.game import enforce_slots_limit_all, take_notice
    enforce_slots_limit_all(conn, app.config["GAME"])
    assert seats(conn) == {0: "slots", 1: "blackjack"}
    assert take_notice(conn, 1) == "Stage 2 is open: slots now have 1 seat, so Agent 2 moved to blackjack."
    enforce_slots_limit_all(conn, app.config["GAME"])                    # nothing left to move: no new notice
    assert take_notice(conn, 1) is None


def test_farm_agents_wait_then_play_blackjack(app, client):
    conn = stage2_player(app, client)
    assert seats(conn) == {0: "slots", 1: "idle"}             # agent 2 left slots when Stage 2 opened
    for _ in range(2):
        assert post_buy(client, "power2").status_code == 200
    assert post_buy(client, "farm").status_code == 200       # slots full, no table yet: waits
    assert seats(conn) == {0: "slots", 1: "idle", 2: "idle"}
    state = client.get("/api/state").get_json()
    assert state["agents"][2]["game"] == "idle" and "Waiting" in state["agents"][2]["waiting"]
    assert post_buy(client, "blackjack").status_code == 200  # the table puts waiting agents on blackjack
    assert seats(conn) == {0: "slots", 1: "blackjack", 2: "blackjack"}
    assert post_buy(client, "farm").status_code == 200
    assert seats(conn)[3] == "blackjack"
    # new agents start from the pretrained play table with no hands of their own
    row = conn.execute("SELECT state, spins FROM agents WHERE player_id = 1 AND slot = 3 AND game = 'blackjack'").fetchone()
    assert row["spins"] == 0 and json.loads(row["state"])["hands"] == 0
    # with a free slots seat, a new farm agent starts on slots
    assert post(client, "/api/assign", {"slot": 0, "game": "blackjack"}).status_code == 200
    assert post_buy(client, "power2").status_code == 200
    assert post_buy(client, "farm").status_code == 200
    assert seats(conn)[4] == "slots"
    state = client.get("/api/state").get_json()
    assert state["agent_count"] == 5 and len(state["agents"]) == 5


def test_assign_refusals_through_the_api(app, client):
    conn = stage2_player(app, client)
    r = post(client, "/api/assign", {"slot": 0, "game": "blackjack"})
    assert r.status_code == 409 and r.get_json()["reason"] == "requires"
    r = post(client, "/api/assign", {"slot": 1, "game": "slots"})
    assert r.status_code == 409 and r.get_json()["reason"] == "slots_full"
    set_levels(conn, blackjack=1, power2=1, farm=1)
    from app.game import create_player_agent
    create_player_agent(conn, 1, app.config["GAME"], slot=2, game="blackjack")
    r = post(client, "/api/assign", {"slot": 2, "game": "slots"})
    assert r.status_code == 409 and r.get_json() == {"error": "Slots are full (1 seat)", "reason": "slots_full"}
    state = client.get("/api/state").get_json()
    assert state["agents"][2]["options"]["slots"] == {"ok": False, "reason": "slots_full",
                                                      "message": "Slots are full (1 seat)"}
    assert post(client, "/api/assign", {"slot": 9, "game": "slots"}).status_code == 400
    assert post(client, "/api/assign", {"slot": "0", "game": "slots"}).status_code == 400
    assert post(client, "/api/assign", {"slot": 0, "game": "poker"}).status_code == 400


def run_ticks(app, conn, n, seed=0, cache=None, flush=True):
    """Tick like the server: through the app's memory cache (shared with the API), then save it."""
    own = cache is not None
    cache = cache if own else app.extensions["bj_cache"]
    rng = np.random.default_rng(seed)
    for _ in range(n):
        tick(conn, app.config["GAME"], rng, cache=cache)
    if not own and flush:
        cache.flush(conn)


def memory(conn, slot, game):
    return conn.execute("SELECT * FROM agents WHERE player_id = 1 AND slot = ? AND game = ?", (slot, game)).fetchone()


def test_switching_games_keeps_memories_separate(app, client):
    conn = stage2_player(app, client, blackjack=1)
    run_ticks(app, conn, 20)
    slots_before = memory(conn, 0, "slots")
    assert slots_before["spins"] > 0
    assert post(client, "/api/assign", {"slot": 0, "game": "blackjack"}).status_code == 200
    run_ticks(app, conn, 40, seed=1)
    bj = memory(conn, 0, "blackjack")
    assert bj["spins"] > 0 and json.loads(bj["state"])["hands"] == bj["spins"]
    assert tuple(memory(conn, 0, "slots")) == tuple(slots_before)      # untouched while on blackjack
    state = client.get("/api/state").get_json()
    card = state["agents"][0]
    assert card["game"] == "blackjack" and "machines" not in card
    assert 0 <= card["blackjack"]["agreement"] <= 1 and len(card["blackjack"]["grid"]["hard"]) == 16
    assert state["basic_grid"] is not None and state["hands_per_second"] > 0
    assert post(client, "/api/assign", {"slot": 0, "game": "slots"}).status_code == 200
    bj = memory(conn, 0, "blackjack")                                   # saved on the switch
    run_ticks(app, conn, 5, seed=2)
    assert memory(conn, 0, "slots")["spins"] > slots_before["spins"]       # picks up where it left off
    assert tuple(memory(conn, 0, "blackjack")) == tuple(bj)              # blackjack memory kept
    assert client.get("/api/state").get_json()["agents"][0]["machines"]


def test_retrain_wipes_only_the_chosen_game(app, client):
    conn = stage2_player(app, client, blackjack=1)
    run_ticks(app, conn, 20)
    assert post(client, "/api/assign", {"slot": 0, "game": "blackjack"}).status_code == 200
    run_ticks(app, conn, 300, seed=1)  # enough hands for a learning-curve point
    r = post(client, "/api/retrain", {"slot": 0, "game": "blackjack"})
    assert r.status_code == 409 and r.get_json()["reason"] == "requires"   # Retrain not bought
    assert post_buy(client, "retrain").status_code == 200
    slots_before = memory(conn, 0, "slots")
    bj_id = memory(conn, 0, "blackjack")["id"]
    assert conn.execute("SELECT COUNT(*) FROM curve_points WHERE agent_id = ?", (bj_id,)).fetchone()[0] > 0
    state = post(client, "/api/retrain", {"slot": 0, "game": "blackjack"}).get_json()
    bj = memory(conn, 0, "blackjack")
    learned = json.loads(bj["state"])
    assert bj["spins"] == 0 and learned["hands"] == 0 and learned["epsilon"] == CFG.bj.epsilon_start
    # back to the pretrained play table, not an empty one; the bet table starts empty
    table = load_pretrained(CFG.bj)
    assert learned["q"] == pytest.approx(table.q.tolist(), abs=1e-5) and learned["visits"] == table.visits.tolist()
    assert learned["bet_counts"] == [0] * 7
    assert conn.execute("SELECT COUNT(*) FROM curve_points WHERE agent_id = ?", (bj_id,)).fetchone()[0] == 0
    assert tuple(memory(conn, 0, "slots")) == tuple(slots_before)
    assert state["agents"][0]["epsilon"] == CFG.bj.epsilon_start
    # Retrain is free and can be used again; slots memory of agent 2 is never touched either
    other = memory(conn, 1, "slots")
    assert post(client, "/api/retrain", {"slot": 0, "game": "slots"}).status_code == 200
    s = json.loads(memory(conn, 0, "slots")["state"])
    assert s["counts"] == [0] * 5 and s["epsilon"] == CFG.epsilon_start
    assert tuple(memory(conn, 1, "slots")) == tuple(other)
    assert post(client, "/api/retrain", {"slot": 0, "game": "dice"}).status_code == 400


def test_memory_cache_keeps_learning_and_flushes(app, client):
    conn = stage2_player(app, client, blackjack=1)
    assert post(client, "/api/assign", {"slot": 1, "game": "blackjack"}).status_code == 200
    cache = MemoryCache(flush_every=5)
    run_ticks(app, conn, 4, cache=cache)
    row = memory(conn, 1, "blackjack")
    assert json.loads(row["state"])["hands"] == 0 and row["spins"] > 0     # counters every tick, tables later
    agent = cache.get(row["id"])
    assert agent.hands == row["spins"] and agent.shoe is not None         # the shoe lives in memory only
    run_ticks(app, conn, 1, cache=cache)
    assert json.loads(memory(conn, 1, "blackjack")["state"])["hands"] == agent.hands
    # Retrain drops the cached copy so the tick can't write the old tables back
    set_levels(conn, retrain=1)
    from app.game import retrain
    retrain(conn, 1, 1, "blackjack", app.config["GAME"], cache)
    assert cache.get(row["id"]) is None
    assert json.loads(memory(conn, 1, "blackjack")["state"])["hands"] == 0
    run_ticks(app, conn, 5, cache=cache)
    fresh = cache.get(row["id"])
    assert fresh is not agent and json.loads(memory(conn, 1, "blackjack")["state"])["hands"] == fresh.hands


def test_blackjack_in_the_tick_and_catch_up(app, client):
    conn = stage2_player(app, client, cash_cents=100_000, blackjack=1, ram=3, bet2=6)
    assert post(client, "/api/assign", {"slot": 0, "game": "blackjack"}).status_code == 200
    run_ticks(app, conn, 50)
    p = conn.execute("SELECT hands, spins, bankroll_cents FROM players WHERE id = 1").fetchone()
    expected_hands = 50 * (1 + 0.5 * 8) * CFG.bj.hands_per_spin
    state = client.get("/api/state").get_json()
    bj = state["agents"][0]["blackjack"]
    assert bj["counting"] and len(bj["bet_table"]) == 7 and bj["count"] is not None
    # hands bet plus hands sat out (the bet table starts below 0, so a new counter mostly watches)
    assert p["hands"] + bj["watched"] == pytest.approx(expected_hands, abs=2) and bj["watched"] > 0
    assert any(b["multiplier"] == 0 for b in bj["bet_table"])            # "sit out" rows
    assert bj["practice_per_hand"] == 0 and bj["spread"] == 2
    assert state["unit"] == 3.0 + 6 * ECON.bet2_step_cents / 100
    # downtime catch-up counts blackjack hands too
    from app.game import catch_up_player
    _, ps = load_players(conn, app.config["GAME"], player_id=1)[0]
    ps.bankroll_cents = 10**9
    out = catch_up_player(ps, app.config["GAME"], 600)
    plays = int(600 * 1.15 * 5 * 0.5)                  # both agents play blackjack (1 slots seat: agent 2 moved)
    assert out.hands == 2 * int(plays * CFG.bj.hands_per_spin) and out.spins == 0


def test_clearing_stage_2_and_its_leaderboard_tab(app, client):
    full = {n: len(p) for n, p in EXPECTED_STAGE2.items()}
    conn = stage2_player(app, client, **{**full, "gpu": 7})
    conn.execute("UPDATE players SET active_seconds = 7380.6 WHERE id = 1")
    assert post_buy(client, "gpu").status_code == 200
    state = client.get("/api/state").get_json()
    assert state["stage2"] == {"cleared": True, "seconds": 7380.6}
    assert all(r["reason"] == "maxed" for r in state["shop2"])
    html = client.get("/").get_data(as_text=True)
    assert "Stage 3 coming soon" in html and "Stage 2 cleared" in html
    # second player clears Stage 1 only: not on the Stage 2 tab
    client.post("/logout", data={"csrf_token": csrf_from(client, "/")})
    signup(client, username="bob")
    conn.execute("UPDATE players SET stage1_seconds = 2000 WHERE username = 'bob'")
    html = client.get("/leaderboard?tab=stage2").get_data(as_text=True)
    body = html.split("<tbody>")[1]
    assert "alice" in body and "bob" not in body and "123:01" in body
    assert "Stage 2 time" in html
    html = client.get("/leaderboard?tab=stage1").get_data(as_text=True).split("<tbody>")[1]
    assert html.index("bob") < html.index("alice")


def test_ram_and_gpu_effect_texts():
    from app.shop import effect_text
    assert [effect_text(ECON, "ram", n) for n in (0, 1, 3, 4, 8)] == [
        "No card counting", "Card counting unlocks at RAM 3", "Card counting, bets up to 2x",
        "Card counting, bets up to 4x", "Card counting, bets up to 12x"]
    assert [effect_text(ECON, "gpu", n) for n in (0, 1, 8)] == [
        "No practice hands", "10 practice hands per real hand", "80 practice hands per real hand"]
