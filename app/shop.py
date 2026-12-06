"""Stage 1 upgrade shop.

The rules are pure functions over (levels, cash) so the server and the pacing bot use the
same code. `buy()` applies one purchase to SQLite in a single transaction.
"""
from __future__ import annotations

import json
import sqlite3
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


def total_cost_dollars(econ: Economy) -> int:
    return sum(cost_dollars(econ, u.name, n) for u in econ.upgrades for n in range(u.max_level))


# ---- effects ---------------------------------------------------------------------------------

def spins_per_tick(econ: Economy, levels: Levels) -> float:
    return econ.base_spins_per_tick + econ.spins_per_cpu_level * levels.get("cpu", 0)


def bet_cents(econ: Economy, levels: Levels) -> int:
    return econ.base_bet_cents + econ.bet_step_cents * levels.get("bet", 0)


def agent_count(levels: Levels) -> int:
    return 1 + levels.get("second_agent", 0)


def exploration_unlocked(levels: Levels) -> bool:
    return levels.get("exploration", 0) >= 1


def effective_floor(cfg: GameConfig, levels: Levels, chosen: float | None) -> float:
    if exploration_unlocked(levels) and chosen is not None:
        return chosen
    return cfg.epsilon_min


def stage1_cleared(econ: Economy, levels: Levels) -> bool:
    return all(levels.get(u.name, 0) >= u.max_level for u in econ.upgrades)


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
    return ""


# ---- purchase checks -------------------------------------------------------------------------

@dataclass(frozen=True)
class Check:
    ok: bool
    cost_cents: int | None
    reason: str | None = None      # maxed | requires | cash | reserve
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
    if cash_cents < cost:
        return Check(False, cost, "cash", "Not enough cash")
    reserve = econ.reserve_bets * bet_cents(econ, levels)
    if cash_cents - cost < reserve:
        return Check(False, cost, "reserve", f"Reserve rule: keep ${reserve / 100:,.0f} ({econ.reserve_bets} bets)")
    return Check(True, cost)


def shop_rows(econ: Economy, levels: Levels, cash_cents: int) -> list[dict]:
    rows = []
    for u in econ.upgrades:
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
    from .game import create_player_agent, game_lock  # avoid an import cycle

    econ = cfg.econ
    econ.upgrade(name)  # KeyError for unknown names
    with game_lock:
        conn.execute("BEGIN IMMEDIATE")  # also serializes against other processes/connections
        try:
            row = conn.execute(
                "SELECT bankroll_cents, active_seconds, stage1_seconds FROM players WHERE id = ?", (player_id,)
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
            if name == "exploration":
                conn.execute("UPDATE players SET explore_floor = COALESCE(explore_floor, ?) WHERE id = ?",
                             (cfg.epsilon_min, player_id))
            if stage1_cleared(econ, levels) and row["stage1_seconds"] is None:
                conn.execute("UPDATE players SET stage1_seconds = active_seconds WHERE id = ?", (player_id,))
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

