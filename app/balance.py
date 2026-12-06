"""Balance report: how a fresh agent does under the real game rules, across many seeds.

    python -m app.balance                 # 100 seeds x 5,000 spins with app/machines.json
    python -m app.balance --seeds 200 --spins 10000

Each seed plays one new agent from the starting bankroll with the real spin code (game.play),
stopping early if it goes broke, exactly as the tick loop would. It reports:

- prefers_5:      share of seeds whose agent's best-looking machine at the end is machine 5
- above_start:    share of seeds that finish with more than the starting bankroll
- not_broke:      share of seeds that can still cover a bet at the end
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from .config import GameConfig, load_game_config
from .game import new_agent, play


@dataclass
class BalanceReport:
    seeds: int
    spins: int
    prefers_5: float
    above_start: float
    not_broke: float
    final_choice: list[int]       # how many seeds ended preferring each machine
    median_bankroll: float        # dollars
    share_on_5_last_1000: float   # median share of the last 1,000 spins played on machine 5


def evaluate(cfg: GameConfig, seeds: int = 100, spins: int = 5000, first_seed: int = 0) -> BalanceReport:
    best = len(cfg.machines) - 1
    final = np.zeros(len(cfg.machines), dtype=int)
    bankrolls, shares = [], []
    for seed in range(first_seed, first_seed + seeds):
        rng = np.random.default_rng(seed)
        agent = new_agent(cfg, rng)
        result = play(agent, cfg, cfg.starting_bankroll_cents, spins, rng)
        final[agent.greedy_action()] += 1
        bankrolls.append(cfg.starting_bankroll_cents + result.profit_cents)
        last = np.array(result.machines[-1000:])
        shares.append(float((last == best).mean()) if len(last) else 0.0)
    bankrolls = np.array(bankrolls)
    return BalanceReport(
        seeds=seeds,
        spins=spins,
        prefers_5=final[best] / seeds,
        above_start=float((bankrolls > cfg.starting_bankroll_cents).mean()),
        not_broke=float((bankrolls >= cfg.bet_cents).mean()),
        final_choice=final.tolist(),
        median_bankroll=float(np.median(bankrolls)) / 100,
        share_on_5_last_1000=float(np.median(shares)),
    )


def describe(cfg: GameConfig) -> str:
    lines = ["machine  win%   payout  return  sd/spin"]
    for m in cfg.machines:
        sd = m.payout * (m.win_chance * (1 - m.win_chance)) ** 0.5
        lines.append(f"{m.id:>7}  {m.win_chance:>4.0%}  {m.payout:>6.2f}x  {m.win_chance * m.payout:>6.3f}  {sd:>7.2f}")
    lines.append(f"epsilon {cfg.epsilon_start} x{cfg.epsilon_decay}/spin, floor {cfg.epsilon_min}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.balance")
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--spins", type=int, default=5000)
    parser.add_argument("--first-seed", type=int, default=0)
    args = parser.parse_args()
    cfg = load_game_config()
    r = evaluate(cfg, args.seeds, args.spins, args.first_seed)
    print(describe(cfg))
    print(f"\nseeds {args.first_seed}-{args.first_seed + r.seeds - 1}: {r.seeds} seeds x {r.spins:,} spins, starting bankroll ${cfg.starting_bankroll_cents / 100:.0f}")
    print(f"  prefers machine 5:          {r.prefers_5:.0%}   (final choice per machine: {r.final_choice})")
    print(f"  bankroll above start:       {r.above_start:.0%}")
    print(f"  not broke (can cover a bet): {r.not_broke:.0%}")
    print(f"  median final bankroll:      ${r.median_bankroll:,.2f}")
    print(f"  median share of last 1,000 spins on machine 5: {r.share_on_5_last_1000:.0%}")


if __name__ == "__main__":
    main()
