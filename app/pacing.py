"""Pacing bot: plays Stage 1 as well as it can and reports how long it takes.

    python -m app.pacing                    # 100 seeds
    python -m app.pacing --seeds 20 --workers 1

It runs a simulated new player through the real game code (game.advance for the agents and
spins, shop.check_purchase for prices, requirements and the reserve rule) at active-play speed,
with no sleeping: one loop step is one tick.

Strategy: after every tick, find the upgrade with the best payback (expected extra income per
dollar) among those whose requirements are met, and buy it as soon as cash and the reserve
rule allow. It waits for the best one rather than buying a worse one sooner. Power has no
income of its own, so its payback is that of the purchase it unlocks, over both prices. After
buying Exploration tuning it sets the floor to the minimum. When broke, it presses Reset at once.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .config import GameConfig, load_game_config
from .game import AgentSlot, PlayerState, advance, new_agent
from .shop import (Levels, agent_count, bet_cents, check_purchase, cost_cents, effective_floor, spins_per_tick,
                   stage1_cleared)

MAX_SECONDS = 4 * 3600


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
    clear_seconds: float | None
    resets: int
    purchases: list[Purchase] = field(default_factory=list)


def simulate(seed: int, cfg: GameConfig | None = None, max_seconds: float = MAX_SECONDS) -> RunResult:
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
            return run
    return run


def _simulate_seed(args: tuple[int, GameConfig | None]) -> RunResult:
    seed, cfg = args
    return simulate(seed, cfg)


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
        """Share of runs that pressed Reset at least once."""
        return sum(1 for r in self.runs if r.resets) / len(self.runs)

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


def run_seeds(seeds: Iterable[int], workers: int | None = None, cfg: GameConfig | None = None) -> PacingReport:
    jobs = [(s, cfg) for s in seeds]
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


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.pacing")
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    cfg = load_game_config()
    report = run_seeds(range(args.first_seed, args.first_seed + args.seeds), args.workers)
    print(format_report(report, cfg))


if __name__ == "__main__":
    main()
