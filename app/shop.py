"""Upgrade shop: Stage 1, and Stage 2 once Stage 1 is cleared.

The rules are pure functions over (levels, cash) so the server and the pacing bot use the
same code. `buy()` applies one purchase to SQLite in a single transaction.
"""
from __future__ import annotations

import json
import sqlite3
from functools import lru_cache
from dataclasses import dataclass

from .config import Economy, GameConfig

Levels = dict[str, int]


def cost_dollars(econ: Economy, name: str, level: int) -> int | None:
    """Price of the next level when the upgrade is at `level`: round(base * growth^level). None when maxed."""
    u = econ.upgrade(name)
    if level >= u.max_level:
        return None
    return round(u.base_cost * econ.cost_growth ** level)


def cost_cents(econ: Economy, name: str, level: int) -> int | None:
    d = cost_dollars(econ, name, level)
    return None if d is None else d * 100


def total_cost_dollars(econ: Economy, stage: int = 1) -> int:
    ups = econ.upgrades if stage == 1 else econ.stage2_upgrades
    return sum(cost_dollars(econ, u.name, n) for u in ups for n in range(u.max_level))


STAGE2 = ("blackjack", "power2", "ram", "gpu", "farm", "bet2", "retrain")


# ---- effects ---------------------------------------------------------------------------------

def spins_per_tick(econ: Economy, levels: Levels) -> float:
    return econ.base_spins_per_tick + econ.spins_per_cpu_level * levels.get("cpu", 0)


def bet_cents(econ: Economy, levels: Levels) -> int:
    """The slots bet, which is also the table minimum. Bet size II doesn't change it (capped at $3)."""
    return min(econ.base_bet_cents + econ.bet_step_cents * levels.get("bet", 0), econ.slots_max_bet_cents)


def bj_unit_cents(econ: Economy, levels: Levels) -> int:
    """The blackjack bet unit: $3.00 + step x Bet size II level."""
    return econ.bet2_base_cents + econ.bet2_step_cents * levels.get("bet2", 0)


def reserve_unit_cents(econ: Economy, levels: Levels) -> int:
    """The reserve rule keeps 50 bets: of the slots bet in Stage 1, of the blackjack unit in Stage 2."""
    return bj_unit_cents(econ, levels) if stage1_cleared(econ, levels) else bet_cents(econ, levels)


def agent_count(levels: Levels) -> int:
    return 1 + levels.get("second_agent", 0) + levels.get("farm", 0)


def blackjack_unlocked(levels: Levels) -> bool:
    return levels.get("blackjack", 0) >= 1


def retrain_unlocked(levels: Levels) -> bool:
    return levels.get("retrain", 0) >= 1


def counting_unlocked(cfg: GameConfig, levels: Levels) -> bool:
    return levels.get("ram", 0) >= cfg.bj.bet_unlock_ram


def exploration_unlocked(levels: Levels) -> bool:
    return levels.get("exploration", 0) >= 1


def effective_floor(cfg: GameConfig, levels: Levels, chosen: float | None) -> float:
    if exploration_unlocked(levels) and chosen is not None:
        return chosen
    return cfg.epsilon_min


def stage1_cleared(econ: Economy, levels: Levels) -> bool:
    return all(levels.get(u.name, 0) >= u.max_level for u in econ.upgrades)


def stage2_cleared(econ: Economy, levels: Levels) -> bool:
    return bool(econ.stage2_upgrades) and all(levels.get(u.name, 0) >= u.max_level for u in econ.stage2_upgrades)


@lru_cache(maxsize=1)
def _bj_rules():
    """The shipped blackjack settings, for the shop's effect texts."""
    from .blackjack import load_rules
    return load_rules()


def effect_text(econ: Economy, name: str, level: int) -> str:
    lv = {name: level}
    if name == "power":
        return f"CPU can reach level {min(econ.cpu_cap_over_power + level, econ.upgrade('cpu').max_level)}"
    if name == "cpu":
        per_second = round(spins_per_tick(econ, lv) * econ.ticks_per_second, 2)
        return f"{per_second:g} spins a second per agent"
    if name == "bet":
        return f"${bet_cents(econ, lv) / 100:.2f} per bet"
    if name == "second_agent":
        return "Two agents play in parallel" if level else "One agent"
    if name == "exploration":
        return "Exploration floor slider unlocked" if level else "Exploration floor fixed"
    if name == "blackjack":
        return "Agents can play blackjack" if level else "No blackjack yet"
    if name == "power2":
        gpu = min(econ.gpu_cap_over_power2 + level, econ.upgrade("gpu").max_level)
        return f"GPU can reach {gpu}, Farm slots {min(level, econ.upgrade('farm').max_level)}"
    if name == "ram":
        bj = _bj_rules()
        if level < bj.bet_unlock_ram:
            return f"Card counting unlocks at RAM {bj.bet_unlock_ram}" if level else "No card counting"
        return f"Card counting, bets up to {bj.max_multiplier(level)}x"
    if name == "gpu":
        n = _bj_rules().practice_hands(level)
        return f"{n} practice hands per real hand" if level else "No practice hands"
    if name == "farm":
        return f"{2 + level} agents"
    if name == "bet2":
        return f"Blackjack unit ${bj_unit_cents(econ, lv) / 100:.2f}"
    if name == "retrain":
        return "Retrain button on each agent" if level else "No retraining"
    return ""


# ---- purchase checks -------------------------------------------------------------------------

@dataclass(frozen=True)
class Check:
    ok: bool
    cost_cents: int | None
    reason: str | None = None      # maxed | requires | gpu_cap | farm_cap | cash | reserve
    message: str = ""


def check_purchase(econ: Economy, levels: Levels, cash_cents: int, name: str) -> Check:
    """Can the player buy the next level of `name`? Checks in order: maxed, requirement, cash, reserve."""
    level = levels.get(name, 0)
    cost = cost_cents(econ, name, level)
    if cost is None:
        return Check(False, None, "maxed", "Maxed")
    if name == "cpu":
        power = levels.get("power", 0)
        if level + 1 > econ.cpu_cap_over_power + power:
            need = level + 1 - econ.cpu_cap_over_power
            return Check(False, cost, "requires", f"Needs Power {need}")
    if name == "second_agent" and levels.get("power", 0) < econ.second_agent_power:
        return Check(False, cost, "requires", f"Needs Power {econ.second_agent_power}")
    if name in STAGE2:
        need = _stage2_requirement(econ, levels, name, level)
        if need is not None:
            return Check(False, cost, *need)
    if cash_cents < cost:
        return Check(False, cost, "cash", "Not enough cash")
    reserve = econ.reserve_bets * reserve_unit_cents(econ, levels)
    if cash_cents - cost < reserve:
        return Check(False, cost, "reserve", f"Reserve rule: keep ${reserve / 100:,.0f} ({econ.reserve_bets} bets)")
    return Check(True, cost)


def _stage2_requirement(econ: Economy, levels: Levels, name: str, level: int) -> tuple[str, str] | None:
    if not stage1_cleared(econ, levels):
        return "requires", "Clear Stage 1 first"
    if name in ("ram", "gpu") and not blackjack_unlocked(levels):
        return "requires", "Needs Blackjack table"
    if name == "gpu" and level + 1 > econ.gpu_cap_over_power2 + levels.get("power2", 0):
        return "gpu_cap", f"GPU cap: needs Power II {level + 1 - econ.gpu_cap_over_power2}"
    if name == "farm" and levels.get("power2", 0) < level + 1:
        return "farm_cap", f"Farm cap: needs Power II {level + 1}"
    if name == "bet2" and levels.get("bet", 0) < econ.upgrade("bet").max_level:
        return "requires", "Needs Bet size at max"
    return None


def shop_rows(econ: Economy, levels: Levels, cash_cents: int, stage: int = 1) -> list[dict]:
    rows = []
    for u in (econ.upgrades if stage == 1 else econ.stage2_upgrades):
        level = levels.get(u.name, 0)
        check = check_purchase(econ, levels, cash_cents, u.name)
        rows.append({
            "name": u.name,
            "label": u.label,
            "level": level,
            "max_level": u.max_level,
            "effect": effect_text(econ, u.name, level),
            "next_effect": effect_text(econ, u.name, level + 1) if level < u.max_level else None,
            "next_cost": None if check.cost_cents is None else check.cost_cents / 100,
            "can_buy": check.ok,
            "reason": check.reason,
            "message": check.message,
        })
    return rows


# ---- game assignment -------------------------------------------------------------------------

GAMES = ("slots", "blackjack")


def seat_for_new_agent(econ: Economy, levels: Levels, seats: dict[int, str]) -> str:
    """New agents start on slots; if the slots are full they play blackjack, or wait for the table."""
    if sum(1 for g in seats.values() if g == "slots") < econ.slots_seats:
        return "slots"
    return "blackjack" if blackjack_unlocked(levels) else "idle"


def check_assign(econ: Economy, levels: Levels, seats: dict[int, str], slot: int, game: str) -> Check:
    """Can agent `slot` switch to `game`? Reasons: unknown | requires | slots_full."""
    if slot not in seats or game not in GAMES:
        return Check(False, None, "unknown", "Unknown agent or game")
    if seats[slot] == game:
        return Check(True, None)
    if game == "blackjack" and not blackjack_unlocked(levels):
        return Check(False, None, "requires", "Buy the Blackjack table first")
    if game == "slots" and sum(1 for s, g in seats.items() if g == "slots" and s != slot) >= econ.slots_seats:
        n = econ.slots_seats
        return Check(False, None, "slots_full", f"Slots are full ({n} seat{'s' if n != 1 else ''})")
    return Check(True, None)


# ---- applying a purchase to SQLite ------------------------------------------------------------

class PurchaseError(Exception):
    def __init__(self, check: Check):
        super().__init__(check.message)
        self.check = check


def load_levels(conn: sqlite3.Connection, player_id: int) -> Levels:
    return {r["name"]: r["level"] for r in conn.execute(
        "SELECT name, level FROM upgrades WHERE player_id = ?", (player_id,))}


def buy(conn: sqlite3.Connection, player_id: int, name: str, cfg: GameConfig) -> Levels:
    """Buy the next level of an upgrade in one transaction. Raises PurchaseError with the reason."""
    from .game import (create_player_agent, enforce_slots_limit, game_lock, load_seats,  # avoid an import cycle
                       set_seat_game)

    econ = cfg.econ
    econ.upgrade(name)  # KeyError for unknown names
    with game_lock:
        conn.execute("BEGIN IMMEDIATE")  # also serializes against other processes/connections
        try:
            row = conn.execute(
                "SELECT bankroll_cents, active_seconds, stage1_seconds, stage2_seconds FROM players WHERE id = ?",
                (player_id,)
            ).fetchone()
            levels = load_levels(conn, player_id)
            check = check_purchase(econ, levels, row["bankroll_cents"], name)
            if not check.ok:
                raise PurchaseError(check)
            new_level = levels.get(name, 0) + 1
            cur = conn.execute(
                "UPDATE players SET bankroll_cents = bankroll_cents - ? WHERE id = ? AND bankroll_cents >= ?",
                (check.cost_cents, player_id, check.cost_cents),
            )
            assert cur.rowcount == 1
            conn.execute(
                """INSERT INTO upgrades (player_id, name, level) VALUES (?, ?, ?)
                   ON CONFLICT (player_id, name) DO UPDATE SET level = excluded.level""",
                (player_id, name, new_level),
            )
            levels[name] = new_level
            if name == "second_agent":
                create_player_agent(conn, player_id, cfg, slot=1)
            if name == "farm":
                seats = load_seats(conn, player_id)
                create_player_agent(conn, player_id, cfg, slot=max(seats) + 1,
                                    game=seat_for_new_agent(econ, levels, seats))
            if name == "blackjack":
                for slot, game in load_seats(conn, player_id).items():
                    if game == "idle":
                        set_seat_game(conn, player_id, slot, "blackjack", cfg)
            if name == "exploration":
                conn.execute("UPDATE players SET explore_floor = COALESCE(explore_floor, ?) WHERE id = ?",
                             (cfg.epsilon_min, player_id))
            if stage1_cleared(econ, levels) and row["stage1_seconds"] is None:
                conn.execute("UPDATE players SET stage1_seconds = active_seconds WHERE id = ?", (player_id,))
                enforce_slots_limit(conn, player_id, cfg, levels)   # Stage 2 opens: one slots seat
            if stage2_cleared(econ, levels) and row["stage2_seconds"] is None:
                conn.execute("UPDATE players SET stage2_seconds = active_seconds WHERE id = ?", (player_id,))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return levels


def set_explore_floor(conn: sqlite3.Connection, player_id: int, floor: float, cfg: GameConfig) -> float:
    econ = cfg.econ
    if not (econ.explore_floor_min - 1e-9 <= floor <= econ.explore_floor_max + 1e-9):
        raise ValueError(f"Floor must be between {econ.explore_floor_min} and {econ.explore_floor_max}.")
    floor = round(floor, 2)
    from .game import game_lock
    with game_lock:
        if not exploration_unlocked(load_levels(conn, player_id)):
            raise PermissionError("Buy Exploration tuning first.")
        conn.execute("UPDATE players SET explore_floor = ? WHERE id = ?", (floor, player_id))
    return floor

