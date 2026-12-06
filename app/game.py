"""Slot game rules and the server-side tick loop."""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import db
from .agents import Agent, EpsilonGreedyAgent, agent_from_state
from .config import GameConfig

log = logging.getLogger(__name__)

# Serializes writes to player rows between the tick thread and request handlers (e.g. Reset).
game_lock = threading.Lock()


def new_agent(cfg: GameConfig, rng: np.random.Generator | None = None) -> EpsilonGreedyAgent:
    return EpsilonGreedyAgent(
        n_arms=len(cfg.machines),
        epsilon=cfg.epsilon_start,
        decay=cfg.epsilon_decay,
        min_epsilon=cfg.epsilon_min,
        rng=rng,
    )


def spin(cfg: GameConfig, machine: int, rng: np.random.Generator) -> int:
    """Play one bet on a machine. Returns the payout in cents (0 on a loss, bet included on a win)."""
    return cfg.payout_cents(machine) if rng.random() < cfg.machines[machine].win_chance else 0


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


def play(agent: Agent, cfg: GameConfig, bankroll_cents: int, n_spins: int, rng: np.random.Generator) -> SpinResult:
    """Let the agent play up to n_spins, stopping early if the bankroll cannot cover a bet."""
    result = SpinResult()
    for _ in range(n_spins):
        if bankroll_cents < cfg.bet_cents:
            break
        machine = agent.choose()
        payout = spin(cfg, machine, rng)
        bankroll_cents += payout - cfg.bet_cents
        agent.update(machine, payout / cfg.bet_cents)  # reward = return per $1 bet
        result.spins += 1
        result.wagered_cents += cfg.bet_cents
        result.payout_cents += payout
        result.payouts.append(payout)
        result.machines.append(machine)
    return result


def rolling_return(payouts: list[int], bet_cents: int) -> float | None:
    return sum(payouts) / (len(payouts) * bet_cents) if payouts else None


def create_player_agent(conn: sqlite3.Connection, player_id: int, cfg: GameConfig) -> None:
    agent = new_agent(cfg)
    conn.execute(
        "INSERT INTO agents (player_id, game, kind, state) VALUES (?, 'slots', ?, ?)",
        (player_id, agent.kind, json.dumps(agent.to_state())),
    )


def _thin_curve(conn: sqlite3.Connection, player_id: int, cfg: GameConfig) -> None:
    """Keep the curve bounded: when it gets too long, drop every other point in its older half."""
    ids = [r[0] for r in conn.execute(
        "SELECT id FROM curve_points WHERE player_id = ? ORDER BY spins", (player_id,))]
    if len(ids) <= cfg.curve_max_points:
        return
    older = ids[: len(ids) // 2]
    drop = older[1::2]
    conn.executemany("DELETE FROM curve_points WHERE id = ?", [(i,) for i in drop])


def tick(conn: sqlite3.Connection, cfg: GameConfig, rng: np.random.Generator) -> int:
    """Advance every active agent by one tick. Returns how many players played."""
    played = 0
    with game_lock:
        rows = conn.execute(
            """SELECT p.id, p.bankroll_cents, p.spins, p.recent_payouts, a.id AS agent_id, a.kind, a.state
               FROM players p JOIN agents a ON a.player_id = p.id AND a.game = 'slots'
               WHERE p.bankroll_cents >= ?""",
            (cfg.bet_cents,),
        ).fetchall()
        if not rows:
            return 0
        conn.execute("BEGIN IMMEDIATE")
        try:
            for row in rows:
                agent = agent_from_state(row["kind"], json.loads(row["state"]), rng)
                result = play(agent, cfg, row["bankroll_cents"], cfg.spins_per_tick, rng)
                if not result.spins:
                    continue
                recent = (json.loads(row["recent_payouts"]) + result.payouts)[-cfg.rolling_window:]
                conn.execute(
                    """UPDATE players SET bankroll_cents = bankroll_cents + ?,
                           lifetime_profit_cents = lifetime_profit_cents + ?,
                           spins = spins + ?, recent_payouts = ?
                       WHERE id = ?""",
                    (result.profit_cents, result.profit_cents, result.spins, json.dumps(recent), row["id"]),
                )
                conn.execute(
                    "UPDATE agents SET state = ?, updated_at = datetime('now') WHERE id = ?",
                    (json.dumps(agent.to_state()), row["agent_id"]),
                )
                before, after = row["spins"], row["spins"] + result.spins
                if after // cfg.curve_every_spins > before // cfg.curve_every_spins or before == 0:
                    conn.execute(
                        "INSERT INTO curve_points (player_id, spins, rolling_return) VALUES (?, ?, ?)",
                        (row["id"], after, rolling_return(recent, cfg.bet_cents)),
                    )
                    _thin_curve(conn, row["id"], cfg)
                played += 1
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return played


def reset_bankroll(conn: sqlite3.Connection, player_id: int, cfg: GameConfig) -> bool:
    """Restore the starting bankroll for a broke player. The agent keeps what it has learned."""
    with game_lock:
        cur = conn.execute(
            "UPDATE players SET bankroll_cents = ?, resets = resets + 1 WHERE id = ? AND bankroll_cents < ?",
            (cfg.starting_bankroll_cents, player_id, cfg.bet_cents),
        )
        return cur.rowcount == 1


class Ticker:
    """The one background thread that runs the game. gunicorn must run exactly one worker."""

    def __init__(self, db_path: Path, cfg: GameConfig, game_speed: float = 1.0, seed: int | None = None):
        self.db_path = db_path
        self.cfg = cfg
        self.interval = 1.0 / game_speed
        self.rng = np.random.default_rng(seed)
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
        next_at = time.monotonic()
        try:
            while not self._stop.is_set():
                try:
                    tick(conn, self.cfg, self.rng)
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
