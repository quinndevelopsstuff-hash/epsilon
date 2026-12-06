"""Pacing bot: plays Stage 1 and then Stage 2 as well as it can and reports how long each takes.

    python -m app.pacing                    # 100 seeds, Stage 1 then Stage 2
    python -m app.pacing --stage 1          # Stage 1 only (the Phase 2 report)
    python -m app.pacing --slots-only       # necessity check: blackjack never played
    python -m app.pacing --search 20        # try the candidate Stage 2 buying orders on 20 seeds
    python -m app.pacing --seeds 20 --workers 1

It runs a simulated new player through the real game code (game.advance for the agents and
spins, shop.check_purchase for prices, requirements and the reserve rule) at active-play speed,
with no sleeping: one loop step is one tick.

Strategy: after every tick, find the upgrade with the best payback (expected extra income per
dollar) among those whose requirements are met, and buy it as soon as cash and the reserve
rule allow. It waits for the best one rather than buying a worse one sooner. Power has no
income of its own, so its payback is that of the purchase it unlocks, over both prices. After
buying Exploration tuning it sets the floor to the minimum. When broke, it presses Reset at once.

Stage 2 (from the tick Stage 1 is cleared): payback is hard to model for RAM and GPU, so the bot
buys in a fixed order (STAGE2_ORDERS; the default is the fastest found by --search), each item as
soon as cash, the reserve rule and its requirements allow. Seats follow the game's rules: two
agents stay on slots; extra agents play blackjack once the table is bought and wait before that.
Once Retrain is owned, the bot retrains a slots agent whose favourite machine isn't the best one
(a player sees this on the agent card) after it has had 2,000 spins to find it.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Iterable

import numpy as np

from .blackjack import BlackjackAgent, basic_policy, counting_multiplier
from .config import GameConfig, load_game_config
from .game import AgentSlot, PlayerState, advance, new_agent, new_bj_agent
from .shop import (STAGE2, Levels, agent_count, bet_cents, bj_unit_cents, check_purchase, cost_cents, effective_floor,
                   seat_for_new_agent, spins_per_tick, stage1_cleared, stage2_cleared)

MAX_SECONDS = 4 * 3600
RETRAIN_AFTER_SPINS = 2000


def model_income(cfg: GameConfig, levels: Levels, floor: float) -> float:
    """Expected steady-state income in dollars per second, once agents have found the best machine."""
    econ = cfg.econ
    ret = (1 - floor) * cfg.best_return + floor * cfg.mean_return
    return agent_count(levels) * spins_per_tick(econ, levels) * econ.ticks_per_second * bet_cents(econ, levels) / 100 * (ret - 1)


def _requirements_met(cfg: GameConfig, levels: Levels, name: str) -> bool:
    check = check_purchase(cfg.econ, levels, 10**12, name)
    return check.ok


def _after(levels: Levels, *names: str) -> Levels:
    out = dict(levels)
    for n in names:
        out[n] = out.get(n, 0) + 1
    return out


def payback(cfg: GameConfig, levels: Levels, floor: float, name: str) -> float:
    """Extra income per second per dollar spent."""
    econ = cfg.econ
    now = model_income(cfg, levels, floor)
    cost = cost_cents(econ, name, levels.get(name, 0)) / 100
    if name == "exploration":
        return (model_income(cfg, levels, econ.explore_floor_min) - now) / cost
    if name != "power":
        return (model_income(cfg, _after(levels, name), floor) - now) / cost
    best = 0.0
    with_power = _after(levels, "power")
    for unlocked in ("cpu", "second_agent"):
        if _requirements_met(cfg, levels, unlocked) or not _requirements_met(cfg, with_power, unlocked):
            continue  # already allowed, or still not allowed after this Power level
        both = cost + cost_cents(econ, unlocked, levels.get(unlocked, 0)) / 100
        best = max(best, (model_income(cfg, _after(levels, "power", unlocked), floor) - now) / both)
    return best


def best_upgrade(cfg: GameConfig, levels: Levels, floor: float) -> str | None:
    options = []
    for u in cfg.econ.upgrades:
        if not _requirements_met(cfg, levels, u.name):
            continue
        cost = cost_cents(cfg.econ, u.name, levels.get(u.name, 0))
        options.append((payback(cfg, levels, floor, u.name), -cost, u.name))
    return max(options)[2] if options else None


# ---- Stage 2 buying orders --------------------------------------------------------------------

def _legal_in_order(cfg: GameConfig, levels: Levels, name: str) -> bool:
    return check_purchase(cfg.econ, levels, 10**12, name).reason not in ("requires", "gpu_cap", "farm_cap", "maxed")


def cheapest_first(cfg: GameConfig, last: tuple[str, ...] = (), first: tuple[str, ...] = ()) -> list[str]:
    """Static Stage 2 order: `first` items as soon as legal, then the cheapest legal next level, with the
    upgrades in `last` held back until nothing else is left (each still in price order)."""
    econ = cfg.econ
    levels: Levels = {u.name: u.max_level for u in econ.upgrades}
    remaining = {u.name: u.max_level for u in econ.stage2_upgrades}
    order: list[str] = []
    while any(remaining.values()):
        def legal(names):
            return [n for n in names if remaining[n] and _legal_in_order(cfg, levels, n)]
        pool = legal(first) or legal([n for n in remaining if n not in last and n not in first]) or legal(remaining)
        if not pool:
            raise ValueError("no legal Stage 2 purchase left")
        name = min(pool, key=lambda n: (n not in first, cost_cents(econ, n, levels.get(n, 0)), n))
        order.append(name)
        levels[name] = levels.get(name, 0) + 1
        remaining[name] -= 1
    return order


def check_order(cfg: GameConfig, order: list[str]) -> None:
    levels: Levels = {u.name: u.max_level for u in cfg.econ.upgrades}
    for name in order:
        if not _legal_in_order(cfg, levels, name):
            raise ValueError(f"illegal Stage 2 order at {name} {levels.get(name, 0) + 1}")
        levels[name] = levels.get(name, 0) + 1
    if not stage2_cleared(cfg.econ, levels):
        raise ValueError("the order does not max every Stage 2 upgrade")


def stage2_orders(cfg: GameConfig) -> dict[str, list[str]]:
    """Candidate orders tried by --search. Keys describe the idea."""
    return {
        "farm last": cheapest_first(cfg, last=("farm",)),
        "retrain first, farm last": cheapest_first(cfg, last=("farm",), first=("retrain",)),
        "retrain first, table and farm last": cheapest_first(cfg, last=("blackjack", "ram", "gpu", "farm"),
                                                             first=("retrain",)),
        "cheapest first": cheapest_first(cfg),
        "retrain first, then cheapest": cheapest_first(cfg, first=("retrain",)),
        "blackjack early (table, farm)": cheapest_first(cfg, first=("blackjack", "power2", "farm")),
        "blackjack early with counting (table, farm, RAM 3)": cheapest_first(
            cfg, first=("blackjack", "power2", "farm", "ram", "ram", "ram")),
    }


DEFAULT_ORDER = "farm last"


@dataclass
class Purchase:
    seconds: float
    name: str
    level: int
    model_income: float          # $/s expected after this purchase
    measured_income: float = 0.0  # $/s actually earned from this purchase to the next (or the clear)


@dataclass
class RunResult:
    seed: int
    clear_seconds: float | None          # Stage 1 clear, from the start
    resets: int                          # in Stage 1
    purchases: list[Purchase] = field(default_factory=list)
    stage2_seconds: float | None = None  # Stage 2 clear, measured from the Stage 1 clear
    stage2_resets: int = 0
    stage2_purchases: list[Purchase] = field(default_factory=list)
    agreement_40: list[float] = field(default_factory=list)   # blackjack agents 40 min into Stage 2
    bj_hands_40: list[int] = field(default_factory=list)
    bj_profit_cents: int = 0
    slots_profit_cents: int = 0
    retrains: int = 0
    stage2_reset_times: list = field(default_factory=list)   # seconds after the Stage 1 clear


def simulate(seed: int, cfg: GameConfig | None = None, max_seconds: float = MAX_SECONDS, stage2: bool = False,
             order: list[str] | None = None, slots_only: bool = False,
             max_stage2_seconds: float = MAX_SECONDS) -> RunResult:
    cfg = cfg or load_game_config()
    econ = cfg.econ
    rng = np.random.default_rng(seed)
    p = PlayerState(econ.starting_bankroll_cents, {}, [AgentSlot(new_agent(cfg, rng))])
    run = RunResult(seed, None, 0)
    t = 0.0
    earned_since = 0  # profit (cents) since the last purchase
    last_purchase_t = 0.0
    dt = econ.tick_seconds
    while t < max_seconds:
        out = advance(p, cfg, rng, 1.0)
        t += dt
        earned_since += out.profit_cents
        if p.bankroll_cents < bet_cents(econ, p.levels):
            p.bankroll_cents = econ.starting_bankroll_cents
            run.resets += 1
        while True:
            floor = effective_floor(cfg, p.levels, p.explore_floor)
            name = best_upgrade(cfg, p.levels, floor)
            if name is None:
                break
            check = check_purchase(econ, p.levels, p.bankroll_cents, name)
            if not check.ok:
                break
            p.bankroll_cents -= check.cost_cents
            p.levels[name] = p.levels.get(name, 0) + 1
            if name == "second_agent":
                p.agents.append(AgentSlot(new_agent(cfg, rng)))
            if name == "exploration":
                p.explore_floor = econ.explore_floor_min
            if run.purchases:
                run.purchases[-1].measured_income = earned_since / 100 / max(t - last_purchase_t, dt)
            earned_since, last_purchase_t = 0, t
            run.purchases.append(Purchase(t, name, p.levels[name],
                                          model_income(cfg, p.levels, effective_floor(cfg, p.levels, p.explore_floor))))
        if stage1_cleared(econ, p.levels):
            run.clear_seconds = t
            if stage2:
                _play_stage2(run, p, cfg, rng, t, order or stage2_orders(cfg)[DEFAULT_ORDER], slots_only,
                             max_stage2_seconds)
            return run
    return run


def _play_stage2(run: RunResult, p: PlayerState, cfg: GameConfig, rng: np.random.Generator, t0: float,
                 order: list[str], slots_only: bool, max_seconds: float) -> None:
    econ = cfg.econ
    dt = econ.tick_seconds
    seats = {i: "slots" for i in range(len(p.agents))}
    for i, slot in enumerate(p.agents):
        slot.seat, slot.game = i, "slots"
    if len(p.agents) > econ.slots_seats:  # Stage 2 opens with fewer slots seats than agents: wait for the table
        for slot in p.agents[econ.slots_seats:]:
            seats[slot.seat] = "idle"
        p.agents = p.agents[:econ.slots_seats]
    retrained_at = {i: 0 for i in seats}
    best = int(np.argmax([m.expected_return for m in cfg.machines]))
    t = 0.0
    nxt = 0
    earned_since, last_t = 0, 0.0
    while t < max_seconds:
        out = advance(p, cfg, rng, 1.0)
        t += dt
        earned_since += out.profit_cents
        run.bj_profit_cents += out.bj_profit_cents
        run.slots_profit_cents += out.profit_cents - out.bj_profit_cents
        if p.bankroll_cents < bet_cents(econ, p.levels):
            p.bankroll_cents = econ.starting_bankroll_cents
            run.stage2_resets += 1
            run.stage2_reset_times.append(t)
        if abs(t - 2400) < dt / 2 + 1e-9:
            bj = [s for s in p.agents if s.game == "blackjack"]
            run.agreement_40 = [s.agent.agreement() for s in bj]
            run.bj_hands_40 = [s.spins for s in bj]
        if p.levels.get("retrain", 0):
            for i, s in enumerate(p.agents):
                if (s.game == "slots" and s.spins - retrained_at.get(s.seat, 0) >= RETRAIN_AFTER_SPINS
                        and s.agent.greedy_action() != best):
                    p.agents[i] = AgentSlot(new_agent(cfg, rng), s.spins, s.credit, [], game="slots", seat=s.seat)
                    retrained_at[s.seat] = s.spins
                    run.retrains += 1
        while nxt < len(order):
            name = order[nxt]
            check = check_purchase(econ, p.levels, p.bankroll_cents, name)
            if not check.ok:
                break
            if BUFFER_UNITS and p.levels.get("ram", 0) >= cfg.bj.bet_unlock_ram and \
                    p.bankroll_cents - check.cost_cents < BUFFER_UNITS * bj_unit_cents(econ, p.levels):
                break       # a counter keeps a bankroll behind its bets
            p.bankroll_cents -= check.cost_cents
            p.levels[name] = p.levels.get(name, 0) + 1
            nxt += 1
            if name == "farm":
                seat = max(seats) + 1
                game = seat_for_new_agent(econ, p.levels, seats)
                if slots_only and game == "blackjack":
                    game = "idle"
                seats[seat] = game
                if game != "idle":
                    _seat_agent(p, cfg, rng, seat, game)
            if name == "blackjack" and not slots_only:
                for seat, game in seats.items():
                    if game == "idle":
                        seats[seat] = "blackjack"
                        _seat_agent(p, cfg, rng, seat, "blackjack")
            if run.stage2_purchases:
                run.stage2_purchases[-1].measured_income = earned_since / 100 / max(t - last_t, dt)
            earned_since, last_t = 0, t
            run.stage2_purchases.append(Purchase(t, name, p.levels[name], 0.0))
        if stage2_cleared(econ, p.levels):
            run.stage2_seconds = t
            return


class OracleAgent(BlackjackAgent):
    """Upper bound for proposals only: plays basic strategy and bets the reference Hi-Lo spread from the
    first hand, i.e. what Stage 2 would look like if blackjack were learned instantly. Never used by the game."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._basic = basic_policy(self.rules)

    def choose_action(self, s: int, can_double: bool) -> int:
        return self._basic(s, can_double)

    def choose_multiplier(self, bucket: int, cap: int | None = None) -> int:
        cap = self.rules.ram_spread[-1] if cap is None else cap
        return cap if bucket - 2 >= 2 else 1     # the spread wherever the count gives the player an edge


ORACLE = False  # set by --oracle in the worker processes
BUFFER_UNITS = 0  # set by --buffer-units: once counting, the bot keeps this many bet units after a purchase


def _seat_agent(p: PlayerState, cfg: GameConfig, rng: np.random.Generator, seat: int, game: str) -> None:
    if game == "blackjack" and ORACLE:
        agent = OracleAgent(epsilon=0.0, min_epsilon=0.0, rules=cfg.bj, rng=rng)
        p.agents.append(AgentSlot(agent, game=game, seat=seat))
        p.agents.sort(key=lambda s: s.seat)
        return
    agent = new_bj_agent(cfg, rng) if game == "blackjack" else new_agent(cfg, rng)
    if game != "blackjack":   # blackjack keeps its own floor (blackjack.json)
        agent.min_epsilon = effective_floor(cfg, p.levels, p.explore_floor)
    p.agents.append(AgentSlot(agent, game=game, seat=seat))
    p.agents.sort(key=lambda s: s.seat)


def _simulate_seed(args: tuple) -> RunResult:
    seed, cfg, *rest = args
    if not rest:
        return simulate(seed, cfg)
    stage2, order, slots_only, *extra = rest
    global ORACLE, BUFFER_UNITS
    ORACLE = bool(extra and extra[0])
    BUFFER_UNITS = int(extra[1]) if len(extra) > 1 else 0
    return simulate(seed, cfg, stage2=stage2, order=order, slots_only=slots_only)


def _finite(values: list[float | None]) -> np.ndarray:
    return np.array([np.inf if v is None else v for v in values], dtype=float)


@dataclass
class PacingReport:
    runs: list[RunResult]

    @property
    def clear_minutes(self) -> np.ndarray:
        return np.array([r.clear_seconds / 60 if r.clear_seconds is not None else np.inf for r in self.runs])

    @property
    def median(self) -> float:
        return float(np.median(self.clear_minutes))

    @property
    def p10(self) -> float:
        return float(np.percentile(self.clear_minutes, 10))

    @property
    def p90(self) -> float:
        return float(np.percentile(self.clear_minutes, 90))

    @property
    def reset_share(self) -> float:
        """Share of runs that pressed Reset at least once (Stage 1)."""
        return sum(1 for r in self.runs if r.resets) / len(self.runs)

    # ---- Stage 2 (minutes from the Stage 1 clear) ----
    @property
    def stage2_minutes(self) -> np.ndarray:
        return _finite([None if r.stage2_seconds is None else r.stage2_seconds / 60 for r in self.runs])

    def stage2_stats(self) -> tuple[float, float, float]:
        m = self.stage2_minutes
        return float(np.median(m)), float(np.percentile(m, 10)), float(np.percentile(m, 90))

    @property
    def stage2_reset_share(self) -> float:
        return sum(1 for r in self.runs if r.stage2_resets) / len(self.runs)

    @property
    def agreement_40(self) -> list[float]:
        return [a for r in self.runs for a in r.agreement_40]

    def steps(self) -> list[dict]:
        """Per purchase step (the bot's buying order is the same every seed): median minute and incomes."""
        n = min(len(r.purchases) for r in self.runs)
        rows = []
        for i in range(n):
            ps = [r.purchases[i] for r in self.runs]
            rows.append({
                "step": i + 1,
                "upgrade": f"{ps[0].name} {ps[0].level}",
                "same_everywhere": len({(q.name, q.level) for q in ps}) == 1,
                "minute": float(np.median([q.seconds / 60 for q in ps])),
                "model_income": ps[0].model_income,
                "measured_income": float(np.median([q.measured_income for q in ps])),
            })
        return rows

    def stage2_steps(self) -> list[dict]:
        """Per Stage 2 purchase: median minute (from the Stage 1 clear, runs that got there) and income after."""
        n = max((len(r.stage2_purchases) for r in self.runs), default=0)
        rows = []
        for i in range(n):
            ps = [r.stage2_purchases[i] for r in self.runs if len(r.stage2_purchases) > i]
            rows.append({
                "step": i + 1,
                "upgrade": f"{ps[0].name} {ps[0].level}",
                "runs": len(ps),
                "minute": float(np.median([q.seconds / 60 for q in ps])),
                "measured_income": float(np.median([q.measured_income for q in ps])),
            })
        return rows


def run_seeds(seeds: Iterable[int], workers: int | None = None, cfg: GameConfig | None = None,
              stage2: bool = False, order: list[str] | None = None, slots_only: bool = False,
              oracle: bool = False, buffer_units: int = 0) -> PacingReport:
    jobs = [(s, cfg, stage2, order, slots_only, oracle, buffer_units) if stage2 else (s, cfg) for s in seeds]
    workers = workers or min(len(jobs), os.cpu_count() or 1)
    if workers <= 1:
        return PacingReport([_simulate_seed(j) for j in jobs])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return PacingReport(list(pool.map(_simulate_seed, jobs, chunksize=max(1, len(jobs) // (workers * 4)))))


def describe_economy(cfg: GameConfig) -> str:
    e = cfg.econ
    return (f"ticks/s {e.ticks_per_second:g} | spins/tick per agent = {e.base_spins_per_tick:g} + "
            f"{e.spins_per_cpu_level:g} x CPU | bet = ${e.base_bet_cents / 100:.2f} + "
            f"${e.bet_step_cents / 100:.2f} x level")


def describe_stage2(cfg: GameConfig) -> str:
    e, b = cfg.econ, cfg.bj
    return (f"Stage 2: {e.slots_seats} slots seat{'s' if e.slots_seats != 1 else ''} at <= ${e.slots_max_bet_cents / 100:.2f} | blackjack "
            f"{b.hands_per_spin:g} hands per slots spin, unit ${e.bet2_base_cents / 100:.2f} + "
            f"${e.bet2_step_cents / 100:.2f} x Bet size II, bets 1x or up to {'/'.join(f'{m}' for m in b.ram_spread)}x by RAM 3-8, "
            f"{b.practice_per_gpu} practice hands per GPU level | "
            f"{b.decks} decks, {b.penetration:.0%} penetration{', double after a hit' if b.double_after_hit else ''}")


def format_report(report: PacingReport, cfg: GameConfig) -> str:
    lines = [describe_economy(cfg), ""]
    mins = report.clear_minutes
    cleared = np.isfinite(mins).sum()
    lines.append(f"{len(report.runs)} seeds, {cleared} cleared Stage 1 within {MAX_SECONDS // 3600} hours")
    lines.append(f"time to clear Stage 1: median {report.median:.1f} min, "
                 f"p10 {report.p10:.1f}, p90 {report.p90:.1f}  (target: median 36-44, p10-p90 inside 30-52)")
    resets = [r.resets for r in report.runs]
    lines.append(f"runs that used Reset: {report.reset_share:.0%}  "
                 f"(resets per run: median {np.median(resets):.0f}, mean {np.mean(resets):.1f}, max {max(resets)})")
    lines.append("")
    lines.append("step  upgrade           minute  income after ($/s): expected  measured")
    steps = report.steps()
    for s in steps:
        flag = "" if s["same_everywhere"] else "  (order varies by seed)"
        measured = "     n/a" if s is steps[-1] else f"{s['measured_income']:>8.2f}"
        lines.append(f"{s['step']:>4}  {s['upgrade']:<16} {s['minute']:>7.1f}  "
                     f"{s['model_income']:>27.2f}  {measured}{flag}")
    return "\n".join(lines)


def _fmt(v: float) -> str:
    return f"{v:.1f}" if np.isfinite(v) else "not cleared"


def format_stage2(report: PacingReport, cfg: GameConfig, label: str = "", steps: bool = True) -> str:
    med, p10, p90 = report.stage2_stats()
    m = report.stage2_minutes
    lines = [describe_stage2(cfg) + (f"  [{label}]" if label else "")]
    lines.append(f"{len(report.runs)} seeds, {int(np.isfinite(m).sum())} cleared Stage 2 within "
                 f"{MAX_SECONDS // 3600} hours of the Stage 1 clear")
    lines.append(f"time to clear Stage 2 (from the Stage 1 clear): median {_fmt(med)} min, p10 {_fmt(p10)}, "
                 f"p90 {_fmt(p90)}  (target: median 72-88, p10-p90 inside 60-105)")
    resets = [r.stage2_resets for r in report.runs]
    lines.append(f"runs that used Reset in Stage 2: {report.stage2_reset_share:.0%}  (resets per run: median "
                 f"{np.median(resets):.0f}, mean {np.mean(resets):.1f}, max {max(resets)})")
    lines.append(f"profit in Stage 2, median per run: slots ${np.median([r.slots_profit_cents for r in report.runs]) / 100:,.0f}"
                 f", blackjack ${np.median([r.bj_profit_cents for r in report.runs]) / 100:,.0f}; "
                 f"stuck slots agents retrained: {sum(r.retrains for r in report.runs)}")
    agree = report.agreement_40
    if agree:
        hands = [h for r in report.runs for h in r.bj_hands_40]
        lines.append(f"blackjack agents 40 min into Stage 2: median agreement {np.median(agree):.1%} "
                     f"(p10 {np.percentile(agree, 10):.1%}, p90 {np.percentile(agree, 90):.1%}) over {len(agree)} agents,"
                     f" median {np.median(hands):,.0f} hands played  (target: median >= 80%)")
    else:
        lines.append("blackjack agents 40 min into Stage 2: none playing yet")
    if steps:
        lines.append("")
        lines.append("step  upgrade        minute  income after ($/s, measured)   runs")
        rows = report.stage2_steps()
        for s in rows:
            measured = "     n/a" if s is rows[-1] else f"{s['measured_income']:>8.2f}"
            lines.append(f"{s['step']:>4}  {s['upgrade']:<13} {s['minute']:>7.1f}  {measured:>29}   {s['runs']:>4}")
    return "\n".join(lines)


def with_overrides(cfg: GameConfig, slots_seats: int | None = None, hands_per_spin: float | None = None,
                   bet2_step: int | None = None, double_after_hit: bool = False,
                   bet2_base: int | None = None, bj_set: dict | None = None) -> GameConfig:
    """A copy of the config for measuring proposals; the shipped config files are not touched."""
    econ, bj = cfg.econ, cfg.bj
    if bet2_base is not None:
        econ = replace(econ, bet2_base_cents=bet2_base)
    if slots_seats is not None:
        econ = replace(econ, slots_seats=slots_seats)
    if bet2_step is not None:
        econ = replace(econ, bet2_step_cents=bet2_step)
    if hands_per_spin is not None:
        bj = replace(bj, hands_per_spin=hands_per_spin)
    if double_after_hit:
        bj = replace(bj, double_after_hit=True)
    if bj_set:
        bj = replace(bj, **bj_set)
    return replace(cfg, economy=econ, blackjack=bj)


def parse_bj_set(items: list[str] | None) -> dict:
    """--bj alpha_min=0.001 --bj epsilon_min=0.01 ... typed like the Rules field they set."""
    from dataclasses import fields
    from .blackjack import Rules
    types = {f.name: f.default for f in fields(Rules)}
    out = {}
    for item in items or []:
        key, _, value = item.partition("=")
        if key not in types:
            raise SystemExit(f"--bj: unknown blackjack setting {key!r}")
        default = types[key]
        if isinstance(default, bool):
            out[key] = value.lower() in ("1", "true", "yes", "on")
        elif isinstance(default, tuple):
            out[key] = tuple(int(v) for v in value.split(","))
        else:
            out[key] = type(default)(value)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.pacing")
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--stage", type=int, choices=(1, 2), default=2, help="1 = Stage 1 only")
    parser.add_argument("--order", default=DEFAULT_ORDER, help="Stage 2 buying order (see --search)")
    parser.add_argument("--search", type=int, metavar="SEEDS", help="try every candidate Stage 2 order on SEEDS seeds")
    parser.add_argument("--slots-only", action="store_true", help="only the slots-only run (necessity check)")
    parser.add_argument("--no-necessity", action="store_true", help="skip the slots-only comparison run")
    proposal = parser.add_argument_group("proposals (measured only; the config files are not changed)")
    proposal.add_argument("--slots-seats", type=int)
    proposal.add_argument("--hands-per-spin", type=float)
    proposal.add_argument("--bet2-step", type=int, help="cents")
    proposal.add_argument("--bet2-base", type=int, help="blackjack unit at Bet size II level 0, cents")
    proposal.add_argument("--double-after-hit", action="store_true")
    proposal.add_argument("--ram-spread", help="largest bet at RAM 3..8, e.g. 2,4,6,8,10,12")
    proposal.add_argument("--bj", action="append", metavar="KEY=VALUE",
                          help="override a blackjack.json setting, e.g. --bj epsilon_min=0.01 (repeatable)")
    proposal.add_argument("--no-ram-gpu", action="store_true",
                          help="RAM and GPU are bought as usual but have no effect (no count, no practice hands)")
    parser.add_argument("--buffer-units", type=int, default=0,
                        help="bot strategy: once counting, keep this many blackjack units after each purchase")
    proposal.add_argument("--oracle", action="store_true",
                          help="upper bound: blackjack agents play basic strategy and the reference spread from the start")
    args = parser.parse_args()
    bj_set = parse_bj_set(args.bj)
    if args.no_ram_gpu:
        bj_set["ram_gpu_effects"] = False
    cfg = with_overrides(load_game_config(), args.slots_seats, args.hands_per_spin, args.bet2_step,
                         args.double_after_hit, args.bet2_base, bj_set)
    if args.ram_spread:
        cfg = replace(cfg, blackjack=replace(cfg.bj, ram_spread=tuple(int(m) for m in args.ram_spread.split(","))))
    oracle = args.oracle
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    orders = stage2_orders(cfg)
    if args.search:
        print(f"Stage 2 buying orders over {args.search} seeds (minutes from the Stage 1 clear):")
        for name, order in orders.items():
            rep = run_seeds(range(args.search), args.workers, cfg, stage2=True, order=order, oracle=oracle, buffer_units=args.buffer_units)
            med, p10, p90 = rep.stage2_stats()
            print(f"  {name:<52} median {_fmt(med):>11}  p10 {_fmt(p10):>11}  p90 {_fmt(p90):>11}  "
                  f"Reset in {rep.stage2_reset_share:.0%} of runs")
        return
    if args.stage == 1:
        print(format_report(run_seeds(seeds, args.workers, cfg), cfg))
        return
    order = orders[args.order]
    if not args.slots_only:
        report = run_seeds(seeds, args.workers, cfg, stage2=True, order=order, oracle=oracle, buffer_units=args.buffer_units)
        print(format_report(report, cfg))
        print()
        print(f"Stage 2 buying order ({args.order}): " + ", ".join(order))
        print(format_stage2(report, cfg))
    if args.slots_only or not args.no_necessity:
        alone = run_seeds(seeds, args.workers, cfg, stage2=True, order=order, slots_only=True, buffer_units=args.buffer_units)
        print()
        print("Necessity check: blackjack never played (extra agents wait), same buying order")
        print(format_stage2(alone, cfg, "slots only", steps=False))
        if not args.slots_only:
            normal, slots = report.stage2_stats()[0], alone.stage2_stats()[0]
            ok = (not np.isfinite(slots)) or slots >= 1.5 * normal
            print(f"slots only / normal median: {slots / normal:.2f}x  (target: >= 1.5x, or no clear within 4 hours): "
                  f"{'PASS' if ok else 'MISS'}")
            bare_cfg = replace(cfg, blackjack=replace(cfg.bj, ram_gpu_effects=False))
            bare = run_seeds(seeds, args.workers, bare_cfg, stage2=True, order=order, oracle=oracle, buffer_units=args.buffer_units)
            print()
            print("RAM/GPU check: RAM and GPU bought as usual but with no effect (no count, no practice hands)")
            print(format_stage2(bare, bare_cfg, "no RAM/GPU effects", steps=False))
            slow = bare.stage2_stats()[0]
            ok = (not np.isfinite(slow)) or slow >= 1.1 * normal
            print(f"no RAM/GPU / normal median: {slow / normal:.2f}x  (target: >= 1.1x): {'PASS' if ok else 'MISS'}")


if __name__ == "__main__":
    main()
