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

from .blackjack import (BUCKET_LABELS, BlackjackAgent, Rules, Shoe, basic_policy, basic_tables, bucket_index,
                        counting_multiplier, load_rules, play_hand, state_weights)

HOUSE_TARGET = (-0.008, -0.003)
COUNT_TARGET = (0.003, 0.015)
AGREEMENT_TARGET = 0.90
# Play learning from an empty table is measured without the count: RAM and GPU don't change how play is
# learned, and with sit_out an empty-table agent with the count watches almost every hand (its bet table
# starts below 0), so it never plays enough real hands to learn. Game agents start pretrained.
LEVELS = ((0, 0),)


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


def sweep_edges(hands: int = 4_000_000, workers: int | None = None, base: Rules | None = None):
    """Every allowed rule setting: decks 4-8, penetration 65-80%, dealer stands or hits soft 17."""
    base = base or load_rules()
    out = []
    for h17 in (False, True):
        for decks in (4, 5, 6, 7, 8):
            for pen in (0.65, 0.70, 0.75, 0.80):
                r = replace(base, decks=decks, penetration=pen, dealer_hits_soft17=h17)
                out.append((r, measure_edges(r, hands, workers)))
    return out


def format_sweep(results, hands: int) -> list[str]:
    lines = [f"every allowed setting, {hands:,} hands each (house edge = basic strategy, flat bet; counting = "
             f"reference spread 1/2/4/8x). Standard error: about 0.06% (house), 0.1% (counting)",
             "decks  reshuffle  dealer soft 17 | house edge  counting edge | both in range"]
    for r, e in results:
        ok = HOUSE_TARGET[0] <= e.house_edge <= HOUSE_TARGET[1] and COUNT_TARGET[0] <= e.counting_edge <= COUNT_TARGET[1]
        lines.append(f"{r.decks:>5}  {r.penetration:>9.0%}  {'hits' if r.dealer_hits_soft17 else 'stands':>14} | "
                     f"{e.house_edge * 100:+9.3f}%  {e.counting_edge * 100:+12.3f}% | {'yes' if ok else 'no'}")
    best_h = max(results, key=lambda t: t[1].house_edge)
    best_c = max(results, key=lambda t: t[1].counting_edge)
    lines.append(f"best house edge: {describe_rules(best_h[0])}: {best_h[1].house_edge * 100:+.3f}%")
    lines.append(f"best counting edge: {describe_rules(best_c[0])}: {best_c[1].counting_edge * 100:+.3f}%")
    return lines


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

    def greedy(self, s: int, can_double: bool) -> int:      # watched and practice hands play the chart too
        return self._basic(s, can_double)


def _learn_job(args: tuple) -> LearnRun:
    rules, seed, ram, gpu, hands, every, floor, basic_play, pretrained = args
    if pretrained:
        agent = BlackjackAgent.new(rules, rng=np.random.default_rng(seed))
    else:
        cls = BasicPlayAgent if basic_play else BlackjackAgent
        agent = cls(min_epsilon=floor, rules=replace(rules, pretrained=""), rng=np.random.default_rng(seed))
    run = LearnRun(seed, ram, gpu, [], [], [])
    done = 0
    while done < hands:
        agent.play(10**12, every, 100, 100, ram, gpu)
        done += every
        run.checkpoints.append(done)
        run.agreement.append(agent.agreement())
        cap = max(rules.ram_spread)
        run.big_bets.append(min(agent.greedy_multiplier(5, cap), agent.greedy_multiplier(6, cap)) >= 4)
    return run


def learning_runs(rules: Rules, levels=LEVELS, seeds: int = 20, hands: int = 300_000, every: int = 2_000,
                  floor: float = 0.05, workers: int | None = None, basic_play: bool = False,
                  pretrained: bool = False) -> list[LearnRun]:
    jobs = [(rules, s, ram, gpu, hands, every, floor, basic_play, pretrained)
            for ram, gpu in levels for s in range(seeds)]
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


# ---- diagnosis: return and agreement of the play table, greedy and as played live --------------

DIAG_CHECKPOINTS = (1_000, 10_000, 100_000, 1_000_000)
DIAG_GPU = (0, 4, 8)


def evaluate_play(agent: BlackjackAgent, hands: int, epsilon: float, seed: int = 777) -> float:
    """Average profit per hand (units of the initial bet) of the agent's play table, frozen, flat bet.

    epsilon = 0 plays greedily; otherwise each decision is random with probability epsilon (as live play
    does). The same evaluation shoes are used for every agent (seed), so differences come from the table.
    """
    rules = agent.rules
    shoe = Shoe(rules, np.random.default_rng(seed))
    explore = np.random.default_rng(seed + 1)
    u = iter(explore.random(hands * 12).tolist())
    greedy = agent.greedy

    def choose(s: int, can_double: bool) -> int:
        if epsilon and next(u) < epsilon:
            return int(next(u) * (3 if can_double else 2))
        return greedy(s, can_double)
    total = 0.0
    for _ in range(hands):
        if shoe.needs_shuffle():
            shoe.shuffle()
        total += play_hand(shoe, choose, rules)[0]
    return total / hands


def live_agreement(q, rules: Rules, epsilon: float) -> float:
    """Chance, weighted by how often each decision occurs, that an epsilon-greedy choice matches the chart."""
    first_w, later_w = state_weights(rules.key)
    best_first, best_later = basic_tables(rules.dealer_hits_soft17)
    qa = np.asarray(q, dtype=float).reshape(-1, 3)
    hs = np.where(qa[:, 1] > qa[:, 0], 1, 0)
    with_double = np.where(qa[:, 2] > qa[:, :2].max(axis=1), 2, hs)
    m_first = (with_double == np.array(best_first))
    m_later = (hs == np.array(best_later))
    p_first = (1 - epsilon) * m_first + epsilon / 3
    p_later = (1 - epsilon) * m_later + epsilon / 2
    return float((first_w * p_first).sum() + (later_w * p_later).sum())


@dataclass
class DiagRun:
    seed: int
    gpu: int
    rows: list[tuple[int, float, float, float, float, float]]  # hands, epsilon, ret greedy, ret live, agr g, agr l


def _diag_job(args) -> DiagRun:
    rules, seed, gpu, ram, checkpoints, eval_hands, eps, decay, floor, pretrained = args
    if pretrained:   # as the game makes a new agent: blackjack epsilon settings and the pretrained table
        agent = BlackjackAgent.new(rules, rng=np.random.default_rng(seed))
    else:
        agent = BlackjackAgent(epsilon=eps, decay=decay, min_epsilon=floor, rules=rules,
                               rng=np.random.default_rng(seed))
    run = DiagRun(seed, gpu, [])
    done = 0
    if checkpoints[0] == 0:
        e = agent.epsilon
        run.rows.append((0, e, evaluate_play(agent, eval_hands, 0.0), evaluate_play(agent, eval_hands, e),
                         agent.agreement(), live_agreement(agent.q, rules, e)))
        checkpoints = checkpoints[1:]
    for cp in checkpoints:
        agent.play(10**12, cp - done, 100, 100, ram, gpu)
        done = cp
        e = agent.epsilon
        run.rows.append((cp, e, evaluate_play(agent, eval_hands, 0.0), evaluate_play(agent, eval_hands, e),
                         agent.agreement(), live_agreement(agent.q, rules, e)))
    return run


def diagnose(rules: Rules, gpus=DIAG_GPU, seeds: int = 20, checkpoints=DIAG_CHECKPOINTS, eval_hands: int = 400_000,
             ram: int = 0, epsilon: float = 0.50, decay: float = 0.9995, floor: float = 0.05,
             workers: int | None = None, pretrained: bool = True) -> list[DiagRun]:
    """pretrained=True starts agents as the game does now; False reproduces the old empty start
    (epsilon/decay/floor then apply: by default the slots schedule, 0.50 x 0.9995 per hand, floor 0.05)."""
    jobs = [(rules, s, g, ram, tuple(checkpoints), eval_hands, epsilon, decay, floor, pretrained)
            for g in gpus for s in range(seeds)]
    workers = workers or min(len(jobs), os.cpu_count() or 1)
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_diag_job, jobs))


def format_diagnosis(runs: list[DiagRun], eval_hands: int, label: str = "") -> list[str]:
    seeds = len({r.seed for r in runs})
    lines = [f"play table diagnosis{label}: mean over {seeds} seeds; return = profit per hand in % of the "
             f"initial bet, flat bet, {eval_hands:,} evaluation hands on the same shoes",
             "GPU     hands  epsilon | return greedy  return live | agreement greedy  agreement live"]
    for g in sorted({r.gpu for r in runs}):
        rs = [r for r in runs if r.gpu == g]
        for i, row in enumerate(rs[0].rows):
            col = np.array([r.rows[i] for r in rs])
            m = col.mean(axis=0)
            lines.append(f"{g:>3} {row[0]:>9,}  {m[1]:7.3f} | {m[2] * 100:+12.2f}% {m[3] * 100:+11.2f}% | "
                         f"{m[4] * 100:15.1f}% {m[5] * 100:14.1f}%")
    return lines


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
    lines = [f"learning speed from an empty play table (reference: game agents start pretrained; epsilon floor "
             f"{floor:g}, median over seeds; checkpoints every {runs[0].checkpoints[0]:,} hands up to "
             f"{runs[0].checkpoints[-1]:,})",
             "RAM GPU  practice/hand  hands to 90% agreement     agreement at 10k / 20k / 50k / end   "
             "hands to >=4x at TC 3 and 4+"]
    by_level: dict[tuple[int, int], list[LearnRun]] = {}
    for r in runs:
        by_level.setdefault((r.ram, r.gpu), []).append(r)
    for (ram, gpu), rs in by_level.items():
        cp = rs[0].checkpoints

        def at(h: int) -> float:
            i = min(range(len(cp)), key=lambda k: abs(cp[k] - h))
            return float(np.median([r.agreement[i] for r in rs]))
        counting = ram >= rules.bet_unlock_ram
        bets = (_median_hands([r.hands_to_big_bets() for r in rs]) if counting
                else "    n/a (bet table needs RAM 3)")
        lines.append(f"{ram:>3} {gpu:>3}  {rules.practice_hands(gpu) if counting else 0:>13}  "
                     f"{_median_hands([r.hands_to_agreement() for r in rs])}   "
                     f"{at(10_000):.3f} / {at(20_000):.3f} / {at(50_000):.3f} / {at(cp[-1]):.3f}   {bets}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.blackjack_balance")
    parser.add_argument("--hands", type=int, default=2_000_000)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--learn-hands", type=int, default=300_000)
    parser.add_argument("--bet-hands", type=int, default=30_000)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--quick", action="store_true", help="400,000 hands, 4 seeds, 100,000 learning hands")
    parser.add_argument("--proposal", action="store_true", help="also measure doubling after a hit")
    parser.add_argument("--skip-learning", action="store_true")
    parser.add_argument("--diagnose", action="store_true",
                        help="only the play-table diagnosis: return and agreement after 0/1k/10k/100k/1M hands")
    parser.add_argument("--empty-start", action="store_true",
                        help="diagnose the old start: empty table, epsilon 0.50 x 0.9995, floor 0.05")
    parser.add_argument("--sweep", action="store_true", help="edges for every allowed rule setting")
    args = parser.parse_args()
    if args.sweep:
        n = 1_000_000 if args.quick else 4_000_000
        print("\n".join(format_sweep(sweep_edges(n, args.workers), n)))
        return
    if args.diagnose:
        rules = load_rules()
        n_eval = 100_000 if args.quick else 400_000
        cps = DIAG_CHECKPOINTS if args.empty_start else (0,) + DIAG_CHECKPOINTS
        runs = diagnose(rules, seeds=4 if args.quick else args.seeds, eval_hands=n_eval, workers=args.workers,
                        checkpoints=cps, pretrained=not args.empty_start)
        label = " (old start: empty table)" if args.empty_start else " (pretrained start)"
        print("\n".join(format_diagnosis(runs, n_eval, label)))
        return
    if args.quick:
        args.hands, args.seeds, args.learn_hands, args.bet_hands = 400_000, 4, 100_000, 20_000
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
        print("(RAM 0, GPU 0 only: RAM and GPU don't change play learning, and with the count an empty-table "
              "agent sits out almost every hand)")
        print()
        print("bet table from a pretrained start, as in the game (real hands until it bets big at TC 3 and 4+):")
        runs = learning_runs(rules, levels=((8, 0), (8, 4), (8, 8)), seeds=args.seeds, hands=args.bet_hands,
                             every=1_000, workers=args.workers, pretrained=True)
        print("RAM GPU  practice/hand  real hands to >=4x at TC 3 and 4+")
        for r_ in sorted({(r.ram, r.gpu) for r in runs}):
            rs = [r for r in runs if (r.ram, r.gpu) == r_]
            print(f"{r_[0]:>3} {r_[1]:>3}  {rules.practice_hands(r_[1]):>13}  "
                  f"{_median_hands([r.hands_to_big_bets() for r in rs])}")


if __name__ == "__main__":
    main()
