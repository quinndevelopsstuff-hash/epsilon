"""Slot game rules and the server-side tick loop.

The game logic is in pure functions (`play`, `advance`, `catch_up_player`) that work on plain
Python objects. The tick loop loads players from SQLite, calls them and writes the results back;
the pacing bot calls the same functions without a database.
"""
from __future__ import annotations

import json
import logging
import math
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import db
from .agents import Agent, EpsilonGreedyAgent, agent_from_state
from .config import GameConfig
from .shop import Levels, agent_count, bet_cents, effective_floor, spins_per_tick

log = logging.getLogger(__name__)

# Serializes writes to player rows between the tick thread and request handlers (Reset, Buy...).
game_lock = threading.RLock()


def new_agent(cfg: GameConfig, rng: np.random.Generator | None = None) -> EpsilonGreedyAgent:
    return EpsilonGreedyAgent(
        n_arms=len(cfg.machines),
        epsilon=cfg.epsilon_start,
        decay=cfg.epsilon_decay,
        min_epsilon=cfg.epsilon_min,
        rng=rng,
    )


def spin(cfg: GameConfig, machine: int, rng: np.random.Generator, bet: int | None = None) -> int:
    """Play one bet on a machine. Returns the payout in cents (0 on a loss, bet included on a win)."""
    return cfg.payout_cents(machine, bet) if rng.random() < cfg.machines[machine].win_chance else 0


@dataclass
class SpinResult:
    spins: int = 0
    wagered_cents: int = 0
    payout_cents: int = 0
    payouts: list[int] = field(default_factory=list)
    machines: list[int] = field(default_factory=list)

    @property
    def profit_cents(self) -> int:
        return self.payout_cents - self.wagered_cents


def play(agent: Agent, cfg: GameConfig, bankroll_cents: int, n_spins: int, rng: np.random.Generator,
         bet: int | None = None) -> SpinResult:
    """Let the agent play up to n_spins, stopping early if the bankroll cannot cover a bet."""
    bet = bet or cfg.bet_cents
    result = SpinResult()
    for _ in range(n_spins):
        if bankroll_cents < bet:
            break
        machine = agent.choose()
        payout = spin(cfg, machine, rng, bet)
        bankroll_cents += payout - bet
        agent.update(machine, payout / bet)  # reward = return per $1 bet
        result.spins += 1
        result.wagered_cents += bet
        result.payout_cents += payout
        result.payouts.append(payout)
        result.machines.append(machine)
    return result


def rolling_return(returns: list[float]) -> float | None:
    return sum(returns) / len(returns) if returns else None


# ---- one player, one tick: pure ---------------------------------------------------------------

@dataclass
class AgentSlot:
    agent: EpsilonGreedyAgent
    spins: int = 0
    credit: float = 0.0                  # fractional spins carried to the next tick
    recent: list[float] = field(default_factory=list)  # return per $1 of the last N spins
    id: int | None = None
    curve_point: float | None = None     # set by advance() when a learning-curve point is due


@dataclass
class PlayerState:
    bankroll_cents: int
    levels: Levels
    agents: list[AgentSlot]
    explore_floor: float | None = None
    id: int | None = None


@dataclass
class TickOutcome:
    spins: int = 0
    profit_cents: int = 0


def advance(p: PlayerState, cfg: GameConfig, rng: np.random.Generator, speed: float = 1.0) -> TickOutcome:
    """Play one tick for one player. speed is 1.0 when active, away_speed when away.

    Each agent earns spins_per_tick * speed spins of credit; whole spins are played and the
    fraction carries over, so 3 spins at 50% averages 1.5 spins per tick.
    """
    econ = cfg.econ
    bet = bet_cents(econ, p.levels)
    spt = spins_per_tick(econ, p.levels)
    floor = effective_floor(cfg, p.levels, p.explore_floor)
    out = TickOutcome()
    for slot in p.agents:
        slot.curve_point = None
        slot.agent.min_epsilon = floor
        if p.bankroll_cents < bet:
            continue  # broke: agents wait for a Reset
        slot.credit += spt * speed
        n = int(math.floor(slot.credit + 1e-9))
        slot.credit -= n
        if n <= 0:
            continue
        result = play(slot.agent, cfg, p.bankroll_cents, n, rng, bet)
        p.bankroll_cents += result.profit_cents
        out.spins += result.spins
        out.profit_cents += result.profit_cents
        slot.recent = (slot.recent + [round(c / bet, 4) for c in result.payouts])[-cfg.rolling_window:]
        before, slot.spins = slot.spins, slot.spins + result.spins
        if slot.spins // cfg.curve_every_spins > before // cfg.curve_every_spins:
            slot.curve_point = rolling_return(slot.recent)
    return out


def catch_up_player(p: PlayerState, cfg: GameConfig, seconds: float) -> TickOutcome:
    """Server-downtime catch-up as expected value, at away speed. Agents don't learn; cash stays >= 0."""
    econ = cfg.econ
    bet = bet_cents(econ, p.levels)
    spt = spins_per_tick(econ, p.levels)
    out = TickOutcome()
    for slot in p.agents:
        if p.bankroll_cents < bet:
            break
        spins = int(seconds * econ.ticks_per_second * spt * econ.away_speed)
        true_return = cfg.machines[slot.agent.greedy_action()].expected_return
        profit = round(spins * bet * (true_return - 1))
        new_bankroll = max(0, p.bankroll_cents + profit)
        out.spins += spins
        out.profit_cents += new_bankroll - p.bankroll_cents
        p.bankroll_cents = new_bankroll
    return out


# ---- SQLite ----------------------------------------------------------------------------------

def create_player_agent(conn: sqlite3.Connection, player_id: int, cfg: GameConfig, slot: int = 0) -> None:
    agent = new_agent(cfg)
    conn.execute(
        "INSERT INTO agents (player_id, game, slot, kind, state) VALUES (?, 'slots', ?, ?, ?)",
        (player_id, slot, agent.kind, json.dumps(agent.to_state())),
    )


def load_players(conn: sqlite3.Connection, cfg: GameConfig, rng: np.random.Generator | None = None,
                 player_id: int | None = None) -> list[tuple[sqlite3.Row, PlayerState]]:
    if player_id is None:
        pw, aw, args = "", "", ()
    else:
        pw, aw, args = "WHERE id = ?", "AND player_id = ?", (player_id,)
    players = conn.execute(f"SELECT * FROM players {pw} ORDER BY id", args).fetchall()
    levels: dict[int, Levels] = {}
    for r in conn.execute(f"SELECT player_id, name, level FROM upgrades WHERE 1 {aw}", args):
        levels.setdefault(r["player_id"], {})[r["name"]] = r["level"]
    agents: dict[int, list[AgentSlot]] = {}
    for r in conn.execute(f"SELECT * FROM agents WHERE game = 'slots' {aw} ORDER BY player_id, slot", args):
        agent = agent_from_state(r["kind"], json.loads(r["state"]), rng)
        agents.setdefault(r["player_id"], []).append(
            AgentSlot(agent, r["spins"], r["spin_credit"], json.loads(r["recent_returns"]), r["id"]))
    return [
        (row, PlayerState(row["bankroll_cents"], levels.get(row["id"], {}), agents.get(row["id"], []),
                          row["explore_floor"], row["id"]))
        for row in players
    ]


def _thin_curve(conn: sqlite3.Connection, agent_id: int, cfg: GameConfig) -> None:
    """Keep the curve bounded: when it gets too long, drop every other point in its older half."""
    ids = [r[0] for r in conn.execute(
        "SELECT id FROM curve_points WHERE agent_id = ? ORDER BY spins", (agent_id,))]
    if len(ids) <= cfg.curve_max_points:
        return
    drop = ids[: len(ids) // 2][1::2]
    conn.executemany("DELETE FROM curve_points WHERE id = ?", [(i,) for i in drop])


def _save_agents(conn: sqlite3.Connection, p: PlayerState, cfg: GameConfig) -> None:
    for slot in p.agents:
        conn.execute(
            """UPDATE agents SET state = ?, spins = ?, spin_credit = ?, recent_returns = ?,
                   updated_at = datetime('now') WHERE id = ?""",
            (json.dumps(slot.agent.to_state()), slot.spins, slot.credit, json.dumps(slot.recent), slot.id),
        )
        if slot.curve_point is not None:
            conn.execute(
                "INSERT INTO curve_points (player_id, agent_id, spins, rolling_return) VALUES (?, ?, ?, ?)",
                (p.id, slot.id, slot.spins, slot.curve_point),
            )
            _thin_curve(conn, slot.id, cfg)


def tick(conn: sqlite3.Connection, cfg: GameConfig, rng: np.random.Generator,
         is_active: Callable[[int], bool] = lambda _pid: True, now: float | None = None) -> int:
    """Advance every player by one tick. Returns how many players' agents spun."""
    now = time.time() if now is None else now
    dt = cfg.econ.tick_seconds
    played = 0
    with game_lock:
        conn.execute("BEGIN IMMEDIATE")
        try:
            for row, p in load_players(conn, cfg, rng):
                active = is_active(p.id)
                out = advance(p, cfg, rng, 1.0 if active else cfg.econ.away_speed)
                if active:
                    conn.execute(
                        """UPDATE players SET bankroll_cents = ?, lifetime_profit_cents = lifetime_profit_cents + ?,
                               spins = spins + ?, active_seconds = active_seconds + ?, last_tick_at = ? WHERE id = ?""",
                        (p.bankroll_cents, out.profit_cents, out.spins, dt, now, p.id))
                else:
                    conn.execute(
                        """UPDATE players SET bankroll_cents = ?, lifetime_profit_cents = lifetime_profit_cents + ?,
                               spins = spins + ?, away_seconds = away_seconds + ?, away_spins = away_spins + ?,
                               away_profit_cents = away_profit_cents + ?, last_tick_at = ? WHERE id = ?""",
                        (p.bankroll_cents, out.profit_cents, out.spins, dt, out.spins, out.profit_cents, now, p.id))
                _save_agents(conn, p, cfg)
                played += out.spins > 0
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return played


def catch_up(conn: sqlite3.Connection, cfg: GameConfig, now: float | None = None, game_speed: float = 1.0) -> int:
    """On startup: treat the time since each player's last tick (capped) as away time. Returns players caught up."""
    now = time.time() if now is None else now
    caught = 0
    with game_lock:
        conn.execute("BEGIN IMMEDIATE")
        try:
            for row, p in load_players(conn, cfg):
                if row["last_tick_at"] is None:
                    conn.execute("UPDATE players SET last_tick_at = ? WHERE id = ?", (now, p.id))
                    continue
                seconds = min(max(0.0, now - row["last_tick_at"]) * game_speed, cfg.econ.catchup_cap_seconds)
                out = catch_up_player(p, cfg, seconds)
                conn.execute(
                    """UPDATE players SET bankroll_cents = ?, lifetime_profit_cents = lifetime_profit_cents + ?,
                           spins = spins + ?, away_seconds = away_seconds + ?, away_spins = away_spins + ?,
                           away_profit_cents = away_profit_cents + ?, last_tick_at = ? WHERE id = ?""",
                    (p.bankroll_cents, out.profit_cents, out.spins, seconds, out.spins, out.profit_cents, now, p.id))
                caught += out.spins > 0
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    if caught:
        log.info("caught up %d player(s) for server downtime", caught)
    return caught


def reset_bankroll(conn: sqlite3.Connection, player_id: int, cfg: GameConfig) -> bool:
    """Restore the starting bankroll for a broke player. Agents and upgrades are kept."""
    from .shop import load_levels
    with game_lock:
        bet = bet_cents(cfg.econ, load_levels(conn, player_id))
        cur = conn.execute(
            "UPDATE players SET bankroll_cents = ?, resets = resets + 1 WHERE id = ? AND bankroll_cents < ?",
            (cfg.starting_bankroll_cents, player_id, bet),
        )
        return cur.rowcount == 1


def take_welcome_back(conn: sqlite3.Connection, player_id: int, min_seconds: float = 60.0) -> dict | None:
    """Return (once) what happened while the player was away, then clear it."""
    with game_lock:
        row = conn.execute("SELECT away_seconds, away_spins, away_profit_cents FROM players WHERE id = ?",
                           (player_id,)).fetchone()
        if row is None or (row["away_seconds"] == 0 and row["away_spins"] == 0):
            return None
        conn.execute("UPDATE players SET away_seconds = 0, away_spins = 0, away_profit_cents = 0 WHERE id = ?",
                     (player_id,))
    if row["away_seconds"] < min_seconds:
        return None
    return {"seconds": row["away_seconds"], "spins": row["away_spins"], "profit": row["away_profit_cents"] / 100}


# ---- presence and the background thread -------------------------------------------------------

class Presence:
    """When the server last saw a request from each player (in memory; one worker)."""

    def __init__(self, window_seconds: float = 120.0, clock: Callable[[], float] = time.monotonic):
        self.window = window_seconds
        self.clock = clock
        self._seen: dict[int, float] = {}
        self._lock = threading.Lock()

    def seen(self, player_id: int) -> None:
        with self._lock:
            self._seen[player_id] = self.clock()

    def is_active(self, player_id: int) -> bool:
        with self._lock:
            t = self._seen.get(player_id)
        return t is not None and self.clock() - t < self.window


class Ticker:
    """The one background thread that runs the game. gunicorn must run exactly one worker."""

    def __init__(self, db_path: Path, cfg: GameConfig, game_speed: float = 1.0, seed: int | None = None,
                 presence: Presence | None = None):
        self.db_path = db_path
        self.cfg = cfg
        self.game_speed = game_speed
        self.interval = cfg.econ.tick_seconds / game_speed
        self.rng = np.random.default_rng(seed)
        self.presence = presence or Presence(cfg.econ.active_window_seconds)
        self.last_tick: float | None = None
        self.ticks = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="epsilon-ticker", daemon=True)
        self._thread.start()
        log.info("tick loop started (interval %.3fs)", self.interval)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def is_healthy(self) -> bool:
        if not (self._thread and self._thread.is_alive()):
            return False
        if self.last_tick is None:
            return True  # just started
        return time.monotonic() - self.last_tick < max(10.0, 10 * self.interval)

    def _run(self) -> None:
        conn = db.connect(self.db_path)
        try:
            try:
                catch_up(conn, self.cfg, game_speed=self.game_speed)
            except Exception:
                log.exception("catch-up failed")
            next_at = time.monotonic()
            while not self._stop.is_set():
                try:
                    tick(conn, self.cfg, self.rng, self.presence.is_active)
                except Exception:
                    log.exception("tick failed")
                self.last_tick = time.monotonic()
                self.ticks += 1
                next_at += self.interval
                delay = next_at - time.monotonic()
                if delay < 0:  # fell behind (slow disk etc.): don't try to catch up in a burst
                    next_at = time.monotonic()
                    delay = 0
                self._stop.wait(delay)
        finally:
            conn.close()
