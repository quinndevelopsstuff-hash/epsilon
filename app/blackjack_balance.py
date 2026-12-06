"""Blackjack balance tool: house edge, counting edge and learning speed, using the game's own code.

    python -m app.blackjack_balance                  # full report (2,000,000 hands; 20 seeds per level)
    python -m app.blackjack_balance --quick          # smaller run for a quick look
    python -m app.blackjack_balance --proposal       # also measure the rule change proposed in DESIGN.md

Targets (Phase 3 brief):
- basic strategy, flat bet: the player loses 0.3% to 0.8% of the amount bet;
- Hi-Lo with the spread 1x at TC <= 1, 2x at 2, 4x at 3, 8x at 4+: the player wins 0.3% to 1.5%;
- learning speed by RAM and GPU level: hands to 90% state-weighted agreement with basic strategy,
  and hands until the bet table prefers 4x or more at true counts 3 and 4+.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np

from .blackjack import (BUCKET_LABELS, BlackjackAgent, Rules, Shoe, basic_policy, bucket_index, counting_multiplier,
                        load_rules, play_hand)

HOUSE_TARGET = (-0.008, -0.003)
COUNT_TARGET = (0.003, 0.015)
AGREEMENT_TARGET = 0.90
LEVELS = ((0, 0), (4, 4), (8, 8))


# ---- edges -----------------------------------------------------------------------------------

@dataclass
class EdgeResult:
    hands: int = 0
    flat_profit: float = 0.0        # units
    flat_wagered: float = 0.0       # units including doubles
    count_profit: float = 0.0
    count_bet: float = 0.0          # initial bets with the spread
    bucket_profit: np.ndarray = field(default_factory=lambda: np.zeros(7))
    bucket_hands: np.ndarray = field(default_factory=lambda: np.zeros(7))

    def __add__(self, o: "EdgeResult") -> "EdgeResult":
        return EdgeResult(self.hands + o.hands, self.flat_profit + o.flat_profit, self.flat_wagered + o.flat_wagered,
                          self.count_profit + o.count_profit, self.count_bet + o.count_bet,
                          self.bucket_profit + o.bucket_profit, self.bucket_hands + o.bucket_hands)

    @property
    def house_edge(self) -> float:
        """Player result per unit of initial bet with basic strategy and a flat bet (negative = loses)."""
        return self.flat_profit / self.hands

    @property
    def counting_edge(self) -> float:
        """Player result per unit of initial bet wagered with the counting spread."""
        return self.count_profit / self.count_bet

    @property
    def bucket_edges(self) -> np.ndarray:
        return self.bucket_profit / np.maximum(self.bucket_hands, 1)


def _edge_job(args: tuple[Rules, int, int]) -> EdgeResult:
    """One shoe played with basic strategy. Each hand counts twice: flat, and with the spread."""
    rules, seed, hands = args
    shoe = Shoe(rules, np.random.default_rng(seed))
    policy = basic_policy(rules)
    r = EdgeResult(hands=hands)
    for _ in range(hands):
        if shoe.needs_shuffle():
            shoe.shuffle()
        tc = shoe.true_count
        m = counting_multiplier(tc)
        profit, decisions = play_hand(shoe, policy, rules)
        r.flat_profit += profit
        r.flat_wagered += 2 if decisions and decisions[-1][1] == 2 else 1
        r.count_profit += m * profit
        r.count_bet += m
        b = bucket_index(tc)
        r.bucket_profit[b] += profit
        r.bucket_hands[b] += 1
    return r


def measure_edges(rules: Rules, hands: int = 2_000_000, workers: int | None = None, seed: int = 1) -> EdgeResult:
    workers = workers or min(8, os.cpu_count() or 1)
    chunks = [hands // workers + (1 if i < hands % workers else 0) for i in range(workers)]
    jobs = [(rules, seed * 1000 + i, n) for i, n in enumerate(chunks)]
    if workers == 1:
        parts = [_edge_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_edge_job, jobs))
    total = parts[0]
    for p in parts[1:]:
        total = total + p
    return total


# ---- learning speed --------------------------------------------------------------------------

@dataclass
class LearnRun:
    seed: int
    ram: int
    gpu: int
    checkpoints: list[int]
    agreement: list[float]
    big_bets: list[bool]            # bet table prefers >= 4x at true counts 3 and 4+

    def hands_to_agreement(self, target: float = AGREEMENT_TARGET) -> int | None:
        for h, a in zip(self.checkpoints, self.agreement):
            if a >= target:
                return h
        return None

    def hands_to_big_bets(self) -> int | None:
        """First checkpoint from which the bet table prefers >= 4x at TC 3 and 4+ until the end."""
        if not self.big_bets or not self.big_bets[-1]:
            return None
        i = len(self.big_bets)
        while i > 0 and self.big_bets[i - 1]:
            i -= 1
        return self.checkpoints[i]


class BasicPlayAgent(BlackjackAgent):
    """Plays the basic-strategy chart and learns only the bet table: isolates how fast betting is learned."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._basic = basic_policy(self.rules)

    def choose_action(self, s: int, can_double: bool) -> int:
        return self._basic(s, can_double)


def _learn_job(args: tuple[Rules, int, int, int, int, int, float, bool]) -> LearnRun:
    rules, seed, ram, gpu, hands, every, floor, basic_play = args
    cls = BasicPlayAgent if basic_play else BlackjackAgent
    agent = cls(min_epsilon=floor, rules=rules, rng=np.random.default_rng(seed))
    run = LearnRun(seed, ram, gpu, [], [], [])
    done = 0
    while done < hands:
        agent.play(10**12, every, 100, 100, ram, gpu)
        done += every
        run.checkpoints.append(done)
        run.agreement.append(agent.agreement())
        run.big_bets.append(min(agent.greedy_multiplier(5), agent.greedy_multiplier(6)) >= 4)
    return run


def learning_runs(rules: Rules, levels=LEVELS, seeds: int = 20, hands: int = 300_000, every: int = 2_000,
                  floor: float = 0.05, workers: int | None = None, basic_play: bool = False) -> list[LearnRun]:
    jobs = [(rules, s, ram, gpu, hands, every, floor, basic_play) for ram, gpu in levels for s in range(seeds)]
    workers = workers or min(len(jobs), os.cpu_count() or 1)
    if workers == 1:
        return [_learn_job(j) for j in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_learn_job, jobs))


def _median_hands(values: list[int | None]) -> str:
    """Median over seeds, counting seeds that never got there as infinitely slow."""
    arr = np.array([np.inf if v is None else v for v in values], dtype=float)
    med = np.median(arr)
    reached = int(np.isfinite(arr).sum())
    text = "never" if not np.isfinite(med) else f"{med:,.0f}"
    return f"{text:>9} ({reached}/{len(values)} seeds)"


# ---- report ----------------------------------------------------------------------------------

def describe_rules(rules: Rules) -> str:
    return (f"{rules.decks} decks, reshuffle at {rules.penetration:.0%}, dealer "
            f"{'hits' if rules.dealer_hits_soft17 else 'stands on'} soft 17, blackjack pays "
            f"{rules.blackjack_pays:g}:1, double on the first two cards"
            f"{' or after a hit' if rules.double_after_hit else ''}, no splits, no surrender, no insurance")


def format_edges(e: EdgeResult, rules: Rules) -> list[str]:
    he, ce = e.house_edge, e.counting_edge
    ok_h = HOUSE_TARGET[0] <= he <= HOUSE_TARGET[1]
    ok_c = COUNT_TARGET[0] <= ce <= COUNT_TARGET[1]
    se = 1.15 / np.sqrt(e.hands)
    lines = [
        describe_rules(rules),
        f"basic strategy, flat bet, {e.hands:,} hands: player {he * 100:+.3f}% of the amount bet "
        f"(+-{se * 100:.2f}%; per unit incl. doubles {e.flat_profit / e.flat_wagered * 100:+.3f}%)  "
        f"target -0.8% to -0.3%: {'PASS' if ok_h else 'MISS'}",
        f"Hi-Lo, spread 1/2/4/8x: player {ce * 100:+.3f}% of the amount wagered  "
        f"target +0.3% to +1.5%: {'PASS' if ok_c else 'MISS'}",
        "edge by true count:   " + "  ".join(f"{lab}: {v * 100:+.2f}%" for lab, v in zip(BUCKET_LABELS, e.bucket_edges)),
        "share of hands:       " + "  ".join(f"{lab}: {v * 100:.1f}%" for lab, v in
                                            zip(BUCKET_LABELS, e.bucket_hands / e.hands)),
    ]
    return lines


def format_learning(runs: list[LearnRun], rules: Rules, floor: float = 0.05) -> list[str]:
    lines = [f"learning speed (epsilon floor {floor:g}, median over seeds; checkpoints every "
             f"{runs[0].checkpoints[0]:,} hands up to {runs[0].checkpoints[-1]:,})",
             "RAM GPU  replay  hands to 90% agreement     agreement at 10k / 20k / 50k / end   "
             "hands to >=4x at TC 3 and 4+"]
    by_level: dict[tuple[int, int], list[LearnRun]] = {}
    for r in runs:
        by_level.setdefault((r.ram, r.gpu), []).append(r)
    for (ram, gpu), rs in by_level.items():
        cp = rs[0].checkpoints

        def at(h: int) -> float:
            i = min(range(len(cp)), key=lambda k: abs(cp[k] - h))
            return float(np.median([r.agreement[i] for r in rs]))
        bets = (_median_hands([r.hands_to_big_bets() for r in rs]) if ram >= rules.bet_unlock_ram
                else "    n/a (bet table needs RAM 3)")
        lines.append(f"{ram:>3} {gpu:>3} {rules.replay_capacity(ram):>7,}  "
                     f"{_median_hands([r.hands_to_agreement() for r in rs])}   "
                     f"{at(10_000):.3f} / {at(20_000):.3f} / {at(50_000):.3f} / {at(cp[-1]):.3f}   {bets}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.blackjack_balance")
    parser.add_argument("--hands", type=int, default=2_000_000)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--learn-hands", type=int, default=300_000)
    parser.add_argument("--bet-hands", type=int, default=1_000_000)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--quick", action="store_true", help="400,000 hands, 4 seeds, 100,000 learning hands")
    parser.add_argument("--proposal", action="store_true", help="also measure doubling after a hit")
    parser.add_argument("--skip-learning", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.hands, args.seeds, args.learn_hands, args.bet_hands = 400_000, 4, 100_000, 300_000
    rules = load_rules()
    print("\n".join(format_edges(measure_edges(rules, args.hands, args.workers), rules)))
    if args.proposal:
        prop = replace(rules, double_after_hit=True)
        print("\nproposal:")
        print("\n".join(format_edges(measure_edges(prop, args.hands, args.workers), prop)))
    if not args.skip_learning:
        print()
        runs = learning_runs(rules, seeds=args.seeds, hands=args.learn_hands, workers=args.workers)
        print("\n".join(format_learning(runs, rules)))
        print()
        print("bet table alone (play fixed at basic strategy, so only the bet table learns):")
        runs = learning_runs(rules, levels=((4, 4),), seeds=args.seeds, hands=args.bet_hands, every=10_000,
                             workers=args.workers, basic_play=True)
        print("RAM GPU  hands to >=4x at TC 3 and 4+")
        for r_ in sorted({(r.ram, r.gpu) for r in runs}):
            rs = [r for r in runs if (r.ram, r.gpu) == r_]
            print(f"{r_[0]:>3} {r_[1]:>3}  {_median_hands([r.hands_to_big_bets() for r in rs])}")


if __name__ == "__main__":
    main()
