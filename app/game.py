"""Game rules (slots here, blackjack in blackjack.py) and the server-side tick loop.

The game logic is in pure functions (`play`, `advance`, `catch_up_player`) that work on plain
Python objects. The tick loop loads players from SQLite, calls them and writes the results back;
the pacing bot calls the same functions without a database.

Each player has up to six agent seats. A seat plays one game at a time (slots, blackjack, or idle
while it waits for the Blackjack table), and keeps a separate learned memory per game: one row of
`agents` per (player, seat, game). Switching games keeps both memories.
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
from .blackjack import BlackjackAgent
from .config import GameConfig
from .shop import (Check, Levels, bet_cents, bj_unit_cents, check_assign, effective_floor, retrain_unlocked,
                   spins_per_tick)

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


def new_bj_agent(cfg: GameConfig, rng: np.random.Generator | None = None) -> BlackjackAgent:
    return BlackjackAgent.new(cfg.bj, rng)


def new_memory(cfg: GameConfig, game: str, rng: np.random.Generator | None = None) -> Agent:
    return new_bj_agent(cfg, rng) if game == "blackjack" else new_agent(cfg, rng)


def memory_from_state(cfg: GameConfig, kind: str, state: dict, rng: np.random.Generator | None = None) -> Agent:
    if kind == BlackjackAgent.kind:
        return BlackjackAgent.from_state(state, rng, rules=cfg.bj)
    return agent_from_state(kind, state, rng)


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
    """One seat's memory for the game it is playing."""
    agent: Agent                         # EpsilonGreedyAgent (slots) or BlackjackAgent
    spins: int = 0                       # spins or hands played with this memory
    credit: float = 0.0                  # fractional spins carried to the next tick
    recent: list[float] = field(default_factory=list)  # return per $1 of the last N spins or hands
    id: int | None = None
    curve_point: float | None = None     # set by advance() when a learning-curve point is due
    game: str = "slots"
    seat: int = 0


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
    hands: int = 0
    bj_profit_cents: int = 0      # the blackjack part of profit_cents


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
        # The Stage 1 slider sets the slots floor; blackjack has its own (blackjack.json).
        slot.agent.min_epsilon = cfg.bj.epsilon_min if slot.game == "blackjack" else floor
        if p.bankroll_cents < bet:
            continue  # broke: agents wait for a Reset
        if slot.game == "blackjack":
            _advance_blackjack(p, slot, cfg, spt * speed, bet, out)
            continue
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


def _advance_blackjack(p: PlayerState, slot: AgentSlot, cfg: GameConfig, spins: float, min_bet: int,
                      out: TickOutcome) -> None:
    """Blackjack hands for one seat: hands_per_spin hands per slots spin of credit."""
    slot.credit += spins * cfg.bj.hands_per_spin
    n = int(math.floor(slot.credit + 1e-9))
    slot.credit -= n
    if n <= 0:
        return
    agent: BlackjackAgent = slot.agent  # type: ignore[assignment]
    ram, gpu = (p.levels.get("ram", 0), p.levels.get("gpu", 0)) if cfg.bj.ram_gpu_effects else (0, 0)
    res = agent.play(p.bankroll_cents, n, bj_unit_cents(cfg.econ, p.levels), min_bet, ram, gpu)
    p.bankroll_cents += res.profit_cents
    out.hands += res.hands
    out.profit_cents += res.profit_cents
    out.bj_profit_cents += res.profit_cents
    slot.recent = (slot.recent + res.returns)[-cfg.rolling_window:]
    before, slot.spins = slot.spins, slot.spins + res.hands
    if slot.spins // cfg.curve_every_spins > before // cfg.curve_every_spins:
        slot.curve_point = rolling_return(slot.recent)


def catch_up_player(p: PlayerState, cfg: GameConfig, seconds: float) -> TickOutcome:
    """Server-downtime catch-up as expected value, at away speed. Agents don't learn; cash stays >= 0.

    Slots use the true return of the agent's favourite machine; blackjack uses the agent's recent
    rolling return at one bet unit a hand (no data yet = break even).
    """
    econ = cfg.econ
    bet = bet_cents(econ, p.levels)
    spt = spins_per_tick(econ, p.levels)
    out = TickOutcome()
    for slot in p.agents:
        if p.bankroll_cents < bet:
            break
        plays = int(seconds * econ.ticks_per_second * spt * econ.away_speed)
        if slot.game == "blackjack":
            plays = int(plays * cfg.bj.hands_per_spin)
            recent = rolling_return(slot.recent)
            profit = round(plays * bj_unit_cents(econ, p.levels) * ((recent or 1.0) - 1))
            out.hands += plays
        else:
            true_return = cfg.machines[slot.agent.greedy_action()].expected_return
            profit = round(plays * bet * (true_return - 1))
            out.spins += plays
        new_bankroll = max(0, p.bankroll_cents + profit)
        out.profit_cents += new_bankroll - p.bankroll_cents
        p.bankroll_cents = new_bankroll
    return out


# ---- SQLite ----------------------------------------------------------------------------------

class MemoryCache:
    """Blackjack memories kept in memory between ticks (one gunicorn worker), keyed by agents.id.

    The shoes (real and practice) exist only here. The learned tables are written to SQLite every
    `flush_every` ticks rather than every tick, to spare the SD card; a crash loses at most that
    much learning. Anything that rewrites a memory row (Retrain) must drop() it under game_lock.
    """

    def __init__(self, flush_every: int = 10):
        self.flush_every = flush_every
        self.agents: dict[int, BlackjackAgent] = {}
        self.ticks = 0

    def get(self, agent_id: int) -> BlackjackAgent | None:
        return self.agents.get(agent_id)

    def put(self, agent_id: int, agent: BlackjackAgent) -> None:
        self.agents[agent_id] = agent

    def drop(self, agent_id: int) -> None:
        self.agents.pop(agent_id, None)

    def flush(self, conn: sqlite3.Connection) -> None:
        for agent_id, agent in self.agents.items():
            conn.execute("UPDATE agents SET state = ?, updated_at = datetime('now') WHERE id = ?",
                         (json.dumps(agent.to_state()), agent_id))

    def flush_now(self, db_path: Path) -> None:
        with game_lock:
            conn = db.connect(db_path)
            try:
                conn.execute("BEGIN IMMEDIATE")
                self.flush(conn)
                conn.execute("COMMIT")
            finally:
                conn.close()


def ensure_memory(conn: sqlite3.Connection, player_id: int, slot: int, game: str, cfg: GameConfig) -> int:
    """The agents row holding this seat's memory for `game`, created fresh if missing."""
    row = conn.execute("SELECT id FROM agents WHERE player_id = ? AND slot = ? AND game = ?",
                       (player_id, slot, game)).fetchone()
    if row:
        return row["id"]
    agent = new_memory(cfg, game)
    cur = conn.execute("INSERT INTO agents (player_id, game, slot, kind, state) VALUES (?, ?, ?, ?, ?)",
                       (player_id, game, slot, agent.kind, json.dumps(agent.to_state())))
    return cur.lastrowid


def create_player_agent(conn: sqlite3.Connection, player_id: int, cfg: GameConfig, slot: int = 0,
                        game: str = "slots") -> None:
    """Add an agent seat. It gets a fresh slots memory, plus a blackjack memory if it starts there."""
    conn.execute("INSERT INTO seats (player_id, slot, game) VALUES (?, ?, ?)", (player_id, slot, game))
    ensure_memory(conn, player_id, slot, "slots", cfg)
    if game == "blackjack":
        ensure_memory(conn, player_id, slot, game, cfg)


def load_seats(conn: sqlite3.Connection, player_id: int) -> dict[int, str]:
    return {r["slot"]: r["game"] for r in conn.execute(
        "SELECT slot, game FROM seats WHERE player_id = ? ORDER BY slot", (player_id,))}


def set_seat_game(conn: sqlite3.Connection, player_id: int, slot: int, game: str, cfg: GameConfig) -> None:
    if game != "idle":
        ensure_memory(conn, player_id, slot, game, cfg)
    conn.execute("UPDATE seats SET game = ? WHERE player_id = ? AND slot = ?", (game, player_id, slot))


def enforce_slots_limit(conn: sqlite3.Connection, player_id: int, cfg: GameConfig, levels: Levels) -> list[int]:
    """Once Stage 2 is open, at most econ.slots_seats agents play slots. Extra slots agents (highest seat
    first) move to blackjack, or wait for the table, and the player gets a notice. Returns the moved seats.
    The caller holds game_lock and an open transaction."""
    from .shop import blackjack_unlocked, stage1_cleared
    if not stage1_cleared(cfg.econ, levels):
        return []
    on_slots = [slot for slot, game in load_seats(conn, player_id).items() if game == "slots"]
    moved = on_slots[cfg.econ.slots_seats:]
    if not moved:
        return []
    table = blackjack_unlocked(levels)
    for slot in moved:
        set_seat_game(conn, player_id, slot, "blackjack" if table else "idle", cfg)
    names = " and ".join(f"Agent {slot + 1}" for slot in moved)
    seats = cfg.econ.slots_seats
    where = "to blackjack" if table else "to blackjack; it waits until you buy the Blackjack table"
    notice = (f"Stage 2 is open: slots now have {seats} seat{'s' if seats != 1 else ''}, "
              f"so {names} moved {where}.")
    conn.execute("UPDATE players SET notice = ? WHERE id = ?", (notice, player_id))
    return moved


def enforce_slots_limit_all(conn: sqlite3.Connection, cfg: GameConfig) -> int:
    """At startup: apply the slots limit to players already in Stage 2 (e.g. after upgrading). Returns moves."""
    from .shop import load_levels
    moved = 0
    with game_lock:
        conn.execute("BEGIN IMMEDIATE")
        try:
            for (pid,) in conn.execute("SELECT id FROM players").fetchall():
                moved += len(enforce_slots_limit(conn, pid, cfg, load_levels(conn, pid)))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return moved


def take_notice(conn: sqlite3.Connection, player_id: int) -> str | None:
    """The player's pending notice, cleared once read."""
    row = conn.execute("SELECT notice FROM players WHERE id = ?", (player_id,)).fetchone()
    if row is None or not row["notice"]:
        return None
    conn.execute("UPDATE players SET notice = NULL WHERE id = ?", (player_id,))
    return row["notice"]


class SeatError(Exception):
    def __init__(self, check: Check):
        super().__init__(check.message)
        self.check = check


def assign_game(conn: sqlite3.Connection, player_id: int, slot: int, game: str, cfg: GameConfig) -> None:
    """Switch a seat to slots or blackjack. Raises SeatError (unknown | requires | slots_full)."""
    from .shop import load_levels
    with game_lock:
        conn.execute("BEGIN IMMEDIATE")
        try:
            check = check_assign(cfg.econ, load_levels(conn, player_id), load_seats(conn, player_id), slot, game)
            if not check.ok:
                raise SeatError(check)
            set_seat_game(conn, player_id, slot, game, cfg)
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise


def retrain(conn: sqlite3.Connection, player_id: int, slot: int, game: str, cfg: GameConfig,
            cache: MemoryCache | None = None) -> None:
    """Wipe one seat's memory for one game (epsilon back to its start). The other game's memory is untouched."""
    from .shop import load_levels
    with game_lock:
        conn.execute("BEGIN IMMEDIATE")
        try:
            if not retrain_unlocked(load_levels(conn, player_id)):
                raise SeatError(Check(False, None, "requires", "Buy Retrain first"))
            if slot not in load_seats(conn, player_id) or game not in ("slots", "blackjack"):
                raise SeatError(Check(False, None, "unknown", "Unknown agent or game"))
            agent_id = ensure_memory(conn, player_id, slot, game, cfg)
            agent = new_memory(cfg, game)
            conn.execute(
                """UPDATE agents SET state = ?, spins = 0, spin_credit = 0, recent_returns = '[]',
                       updated_at = datetime('now') WHERE id = ?""", (json.dumps(agent.to_state()), agent_id))
            conn.execute("DELETE FROM curve_points WHERE agent_id = ?", (agent_id,))
            if cache is not None:
                cache.drop(agent_id)
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise


def _load_memory(cfg: GameConfig, r: sqlite3.Row, rng: np.random.Generator | None,
                 cache: MemoryCache | None) -> Agent:
    if r["game"] == "blackjack" and cache is not None:
        agent = cache.get(r["id"])
        if agent is None:
            agent = memory_from_state(cfg, r["kind"], json.loads(r["state"]), rng)
            cache.put(r["id"], agent)  # type: ignore[arg-type]
        return agent
    return memory_from_state(cfg, r["kind"], json.loads(r["state"]), rng)


def load_players(conn: sqlite3.Connection, cfg: GameConfig, rng: np.random.Generator | None = None,
                 player_id: int | None = None, cache: MemoryCache | None = None
                 ) -> list[tuple[sqlite3.Row, PlayerState]]:
    """Players with their upgrades and, per seat that is playing, the memory for its current game."""
    if player_id is None:
        pw, aw, args = "", "", ()
    else:
        pw, aw, args = "WHERE id = ?", "AND player_id = ?", (player_id,)
    players = conn.execute(f"SELECT * FROM players {pw} ORDER BY id", args).fetchall()
    levels: dict[int, Levels] = {}
    for r in conn.execute(f"SELECT player_id, name, level FROM upgrades WHERE 1 {aw}", args):
        levels.setdefault(r["player_id"], {})[r["name"]] = r["level"]
    agents: dict[int, list[AgentSlot]] = {}
    sw = "" if player_id is None else "AND s.player_id = ?"
    for r in conn.execute(
            f"""SELECT a.* FROM seats s JOIN agents a
                ON a.player_id = s.player_id AND a.slot = s.slot AND a.game = s.game
                WHERE s.game != 'idle' {sw} ORDER BY s.player_id, s.slot""", args):
        agent = _load_memory(cfg, r, rng, cache)
        agents.setdefault(r["player_id"], []).append(
            AgentSlot(agent, r["spins"], r["spin_credit"], json.loads(r["recent_returns"]), r["id"],
                      game=r["game"], seat=r["slot"]))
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


def _save_agents(conn: sqlite3.Connection, p: PlayerState, cfg: GameConfig, cache: MemoryCache | None = None) -> None:
    for slot in p.agents:
        if slot.game == "blackjack" and cache is not None:  # learned tables are flushed by the cache
            conn.execute("UPDATE agents SET spins = ?, spin_credit = ?, recent_returns = ? WHERE id = ?",
                         (slot.spins, slot.credit, json.dumps(slot.recent), slot.id))
        else:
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
         is_active: Callable[[int], bool] = lambda _pid: True, now: float | None = None,
         cache: MemoryCache | None = None) -> int:
    """Advance every player by one tick. Returns how many players' agents played."""
    now = time.time() if now is None else now
    dt = cfg.econ.tick_seconds
    played = 0
    with game_lock:
        conn.execute("BEGIN IMMEDIATE")
        try:
            for row, p in load_players(conn, cfg, rng, cache=cache):
                active = is_active(p.id)
                out = advance(p, cfg, rng, 1.0 if active else cfg.econ.away_speed)
                if active:
                    conn.execute(
                        """UPDATE players SET bankroll_cents = ?, lifetime_profit_cents = lifetime_profit_cents + ?,
                               spins = spins + ?, hands = hands + ?, active_seconds = active_seconds + ?,
                               last_tick_at = ? WHERE id = ?""",
                        (p.bankroll_cents, out.profit_cents, out.spins, out.hands, dt, now, p.id))
                else:
                    conn.execute(
                        """UPDATE players SET bankroll_cents = ?, lifetime_profit_cents = lifetime_profit_cents + ?,
                               spins = spins + ?, hands = hands + ?, away_seconds = away_seconds + ?,
                               away_spins = away_spins + ?, away_hands = away_hands + ?,
                               away_profit_cents = away_profit_cents + ?, last_tick_at = ? WHERE id = ?""",
                        (p.bankroll_cents, out.profit_cents, out.spins, out.hands, dt, out.spins, out.hands,
                         out.profit_cents, now, p.id))
                _save_agents(conn, p, cfg, cache)
                played += (out.spins + out.hands) > 0
            if cache is not None:
                cache.ticks += 1
                if cache.ticks % cache.flush_every == 0:
                    cache.flush(conn)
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
                           spins = spins + ?, hands = hands + ?, away_seconds = away_seconds + ?,
                           away_spins = away_spins + ?, away_hands = away_hands + ?,
                           away_profit_cents = away_profit_cents + ?, last_tick_at = ? WHERE id = ?""",
                    (p.bankroll_cents, out.profit_cents, out.spins, out.hands, seconds, out.spins, out.hands,
                     out.profit_cents, now, p.id))
                caught += (out.spins + out.hands) > 0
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
        row = conn.execute("SELECT away_seconds, away_spins, away_hands, away_profit_cents FROM players WHERE id = ?",
                           (player_id,)).fetchone()
        if row is None or (row["away_seconds"] == 0 and row["away_spins"] == 0 and row["away_hands"] == 0):
            return None
        conn.execute("""UPDATE players SET away_seconds = 0, away_spins = 0, away_hands = 0, away_profit_cents = 0
                        WHERE id = ?""", (player_id,))
    if row["away_seconds"] < min_seconds:
        return None
    return {"seconds": row["away_seconds"], "spins": row["away_spins"], "hands": row["away_hands"],
            "profit": row["away_profit_cents"] / 100}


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
                 presence: Presence | None = None, cache: MemoryCache | None = None):
        self.db_path = db_path
        self.cfg = cfg
        self.game_speed = game_speed
        self.interval = cfg.econ.tick_seconds / game_speed
        self.rng = np.random.default_rng(seed)
        self.presence = presence or Presence(cfg.econ.active_window_seconds)
        self.cache = cache if cache is not None else MemoryCache()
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
        try:
            self.cache.flush_now(self.db_path)
        except Exception:
            log.exception("could not save blackjack memories on shutdown")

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
                    tick(conn, self.cfg, self.rng, self.presence.is_active, cache=self.cache)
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
